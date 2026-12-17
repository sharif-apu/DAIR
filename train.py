"""Two-stage DAIR training.

Stage 1 (--stage sdp): pre-train the SDP hybrid VAE on degraded images with
    L = L1(recon, degraded) + beta(t) * KL + lambda_con * SupCon(GAP(x4), task label),
    beta(t) = min(beta_max, beta_max * t / T1).
Stage 2 (--stage restorer): freeze the SDP and train the restoration network with
    L = L1(out, clean) + (1 - SSIM(out, clean)).

The paper trains the SDP once (200K steps) and reuses it for every setting;
stage 2 runs for 500K steps (Adam, lr 1e-5, batch 4, 256x256 patches).

Examples:
    python train.py --config configs/train_6d.yaml --stage sdp
    python train.py --config configs/train_6d.yaml --stage restorer \
        --sdp-weights experiments/dair_6d/sdp_final.pth
"""
import argparse
import os
import time

import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dair.data import PairedDataset, build_sample_list
from dair.losses import SupConLoss, kl_divergence, restoration_loss
from dair.models import SDP, DAIRRestorer


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


def save(path, step, **state):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"step": step, **state}, path)


def psnr(a, b):
    """PSNR of images in [-1, 1] (peak-to-peak range 2)."""
    return 10 * torch.log10(4.0 / torch.mean((a - b) ** 2)).item()


def train_sdp(cfg, loader, out_dir, device, resume=None):
    c = cfg["sdp"]
    model = SDP().to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=float(c["lr"]), betas=(0.9, 0.99))
    supcon = SupConLoss(temperature=c.get("temperature", 0.1))
    step = 0
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["sdp"]); opt.load_state_dict(ck["opt"]); step = ck["step"]

    T1, beta_max, lam = int(c["steps"]), float(c["beta_max"]), float(c["lambda_con"])
    writer = SummaryWriter(os.path.join(out_dir, "tb_sdp"))
    data = infinite(loader)
    t0 = time.time()
    while step < T1:
        degraded, _, labels = next(data)
        degraded, labels = degraded.to(device), labels.to(device)

        x_recon, mu, logvar, _, _, _, x4, _ = model(degraded)
        beta = min(beta_max, beta_max * (step + 1) / T1)
        l_rec = torch.nn.functional.l1_loss(x_recon, degraded)
        l_kl = kl_divergence(mu, logvar)
        l_con = supcon(x4.mean(dim=[2, 3]), labels)
        loss = l_rec + beta * l_kl + lam * l_con

        opt.zero_grad(); loss.backward(); opt.step()
        step += 1

        if step % cfg["log_every"] == 0:
            writer.add_scalar("sdp/loss", loss.item(), step)
            writer.add_scalar("sdp/recon_l1", l_rec.item(), step)
            writer.add_scalar("sdp/kl", l_kl.item(), step)
            writer.add_scalar("sdp/supcon", l_con.item(), step)
            print(f"[sdp] step {step}/{T1}  loss {loss.item():.4f}  rec {l_rec.item():.4f}  "
                  f"kl {l_kl.item():.4f}  con {l_con.item():.4f}  beta {beta:.3f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
        if step % cfg["save_every"] == 0 or step == T1:
            save(os.path.join(out_dir, "sdp_last.pth"), step, sdp=model.state_dict(), opt=opt.state_dict())
    save(os.path.join(out_dir, "sdp_final.pth"), step, sdp=model.state_dict())
    print(f"[sdp] done -> {os.path.join(out_dir, 'sdp_final.pth')}")


def train_restorer(cfg, loader, out_dir, device, sdp_weights, resume=None):
    c = cfg["restorer"]
    sdp = SDP().to(device).eval()
    ck = torch.load(sdp_weights, map_location="cpu", weights_only=False)
    sdp.load_state_dict(ck.get("sdp", ck.get("stateDictED")))
    for p in sdp.parameters():
        p.requires_grad_(False)

    net = DAIRRestorer().to(device).train()
    opt = torch.optim.Adam(net.parameters(), lr=float(c["lr"]), betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min")
    step = 0
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["restorer"]); opt.load_state_dict(ck["opt"]); step = ck["step"]

    T2, plateau_every = int(c["steps"]), int(c.get("plateau_every", 2500))
    writer = SummaryWriter(os.path.join(out_dir, "tb_restorer"))
    data = infinite(loader)
    window, t0 = [], time.time()
    while step < T2:
        degraded, clean, _ = next(data)
        degraded, clean = degraded.to(device), clean.to(device)

        with torch.no_grad():
            _, mu, _, x1, x2, x3, x4, _ = sdp(degraded, skip_decoder=True)
        out, _ = net(degraded, x1, x2, x3, x4, mu)
        loss = restoration_loss(out, clean)

        opt.zero_grad(); loss.backward(); opt.step()
        step += 1
        window.append(loss.item())
        if step % plateau_every == 0:
            sched.step(sum(window) / len(window)); window = []

        if step % cfg["log_every"] == 0:
            p = psnr(out.detach(), clean)
            writer.add_scalar("restorer/loss", loss.item(), step)
            writer.add_scalar("restorer/psnr", p, step)
            print(f"[restorer] step {step}/{T2}  loss {loss.item():.4f}  psnr {p:.2f}  "
                  f"lr {opt.param_groups[0]['lr']:.1e}  {time.time() - t0:.0f}s", flush=True)
        if step % cfg["save_every"] == 0 or step == T2:
            save(os.path.join(out_dir, "restorer_last.pth"), step,
                 restorer=net.state_dict(), opt=opt.state_dict())
    save(os.path.join(out_dir, "dair_final.pth"), step,
         sdp=sdp.state_dict(), restorer=net.state_dict())
    print(f"[restorer] done -> {os.path.join(out_dir, 'dair_final.pth')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["sdp", "restorer"], required=True)
    ap.add_argument("--sdp-weights", help="SDP weights for stage 2 (sdp_final.pth or a released DAIR file)")
    ap.add_argument("--resume", help="Resume from sdp_last.pth / restorer_last.pth")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = os.path.join(cfg.get("output_dir", "experiments"), cfg["name"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.get("seed", 0))

    d = cfg["data"]
    samples = build_sample_list(d["root"], d["tasks"], seed=cfg.get("seed", 0))
    dataset = PairedDataset(samples, d.get("patch_size", 256), d.get("resize_labels", []))
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True,
                        num_workers=cfg.get("num_workers", 4), drop_last=True, pin_memory=True)

    if args.stage == "sdp":
        train_sdp(cfg, loader, out_dir, device, args.resume)
    else:
        if not args.sdp_weights:
            ap.error("--stage restorer needs --sdp-weights")
        train_restorer(cfg, loader, out_dir, device, args.sdp_weights, args.resume)


if __name__ == "__main__":
    main()
