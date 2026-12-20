import torch.nn as nn
from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.archs.mambair_arch import MambaIR, VSSBlock

class LightLocal(nn.Module):
    """Replaces CAB: depthwise 3x3 -> GELU -> pointwise 1x1."""
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, 1, 0, bias=False))
    def forward(self, x):
        return self.body(x)

class SCVSSBlock(VSSBlock):
    """Same SS2D; light local branch; scale on the branch instead of the skip."""
    def forward(self, input, x_size):
        B, L, C = input.shape
        input = input.view(B, *x_size, C).contiguous()
        x = input + self.drop_path(self.self_attention(self.ln_1(input))) * self.skip_scale
        local = self.conv_blk(self.ln_2(x).permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1).contiguous()
        x = x + local * self.skip_scale2
        return x.view(B, -1, C).contiguous()

@ARCH_REGISTRY.register()
class MambaIRSC(MambaIR):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for group in self.layers:
            for blk in group.residual_group.blocks:
                blk.conv_blk = LightLocal(self.embed_dim)
                blk.__class__ = SCVSSBlock
