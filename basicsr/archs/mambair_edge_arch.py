import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.archs.mambair_arch import MambaIR

@ARCH_REGISTRY.register()
class MambaIREdge(MambaIR):
    """MambaIR + Laplacian edge input added to the shallow features."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        lap = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])
        self.register_buffer('lap_kernel', lap.view(1, 1, 3, 3).repeat(3, 1, 1, 1))  # fixed, not learned
        self.conv_edge = nn.Conv2d(3, self.embed_dim, 3, 1, 1)                      # learned
        nn.init.zeros_(self.conv_edge.weight); nn.init.zeros_(self.conv_edge.bias)  # start = baseline

    def forward(self, x):
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range
        edge = F.conv2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), self.lap_kernel, groups=3)
        x = self.conv_first(x) + self.conv_edge(edge)
        x = self.conv_after_body(self.forward_features(x)) + x
        x = self.conv_before_upsample(x)
        x = self.conv_last(self.upsample(x))
        return x / self.img_range + self.mean
