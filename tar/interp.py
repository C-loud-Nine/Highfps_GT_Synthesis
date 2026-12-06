"""Flow-based frame synthesis at an arbitrary time (RAFT-Large flow, time-conditioned warping of Jiang et al. 2018)."""
import shutil
import subprocess

import numpy as np
import torch
import torch.nn.functional as F


class Interpolator:
    """Synthesise a frame at fraction tau between two recorded frames."""

    def __init__(self, device=None):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        w = Raft_Large_Weights.DEFAULT
        self.raft = raft_large(weights=w).to(self.device).eval()
        self.tf = w.transforms()

    def _t(self, img):
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().to(self.device) / 255.0

    @torch.no_grad()
    def flows(self, a, b):
        """Bidirectional RAFT flow between two RGB frames (H x W x 3, 0..255; H and W divisible by 8)."""
        x0, x1 = self._t(a), self._t(b)
        i0, i1 = self.tf(torch.cat([x0, x1]), torch.cat([x1, x0]))
        f = self.raft(i0, i1)[-1]
        return x0, x1, f[0:1], f[1:2]

    def _bwarp(self, x, f):
        _, _, h, w = x.shape
        gy, gx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
        gx = (gx[None] + f[:, 0]) / (w - 1) * 2 - 1
        gy = (gy[None] + f[:, 1]) / (h - 1) * 2 - 1
        return F.grid_sample(x, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=True)

    @torch.no_grad()
    def synth(self, fl, tau):
        """Frame at fraction tau in (0, 1) from the output of flows(); returns float32 H x W x 3 in 0..255."""
        x0, x1, f01, f10 = fl
        ft0 = -(1 - tau) * tau * f01 + tau * tau * f10
        ft1 = (1 - tau) ** 2 * f01 - tau * (1 - tau) * f10
        out = (1 - tau) * self._bwarp(x0, ft0) + tau * self._bwarp(x1, ft1)
        return out[0].permute(1, 2, 0).clamp(0, 1).mul(255).cpu().numpy()

    @torch.no_grad()
    def motion_px(self, a, b):
        """Mean flow magnitude between two frames (the blur length when a and b bound the exposure)."""
        return float(self.flows(a, b)[2][0].norm(dim=0).mean())


def decode(path, ffmpeg=None):
    """Yield (index, frame) for every coded frame once, in presentation order, as RGB uint8 arrays."""
    ffmpeg = ffmpeg or shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found")
    probe = subprocess.run([shutil.which("ffprobe") or "ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, check=True)
    w, h = map(int, probe.stdout.strip().split(",")[:2])
    cmd = [ffmpeg, "-v", "error", "-ignore_editlist", "1", "-noautorotate", "-i", str(path), "-map", "0:v:0",
           "-vsync", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 2)
    n, i = w * h * 3, 0
    try:
        while True:
            b = pr.stdout.read(n)
            if len(b) < n:
                break
            yield i, np.frombuffer(b, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        pr.kill(); pr.stdout.close(); pr.wait()
