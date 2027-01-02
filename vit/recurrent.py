"""Exportable stages for downstream routing on unmasked dense inputs."""

from copy import copy
from dataclasses import replace

from torch import Tensor, nn

from .transformer import _pass_block
from .vit import ViT


class _Stage(nn.Module):
    def __init__(self, model: ViT):
        super().__init__()
        if not model.config.recurrent_blocks or model.training:
            raise ValueError("Expected a recurrent ViT in evaluation mode")
        # Retain only tensors consumed by this stage in serialized programs.
        self.model = copy(model)
        self.model._modules = model._modules.copy()
        self.model._parameters = model._parameters.copy()
        self.model.blocks = nn.ModuleList(model.blocks)
        self.model.iteration_params = nn.ModuleList()
        self.model.heads = nn.ModuleDict()
        self.end = model.config.depth - model.config.recurrent_suffix_blocks
        self.start = self.end - model.config.recurrent_blocks


class InitialEncoder(_Stage):
    """Run the stem and prefix once. Rotation tables are independent of batch size."""

    def __init__(self, model: ViT):
        super().__init__(model)
        for i in range(self.start, len(model.blocks)):
            self.model.blocks[i] = nn.Identity()
        del self.model.output_norm

    def forward(self, images: Tensor, conditioning: Tensor | None = None) -> tuple[Tensor, tuple[Tensor | None, ...]]:
        state, _, prepared = self.model._prepare_encoder(images, conditioning=conditioning)
        tables: list[Tensor | None] = []
        for table in prepared:
            assert table is None or isinstance(table, Tensor)
            tables.append(table)
        rotations = tuple(tables)
        state = self.model._run_blocks(state, rotations, 0, self.start, 0, conditioning)
        return state, rotations[self.start :]


class RecurrentStep(_Stage):
    """Run one one-based pass, returning raw continuation state and normalized dense readout."""

    def __init__(self, model: ViT, iteration: int):
        super().__init__(model)
        if type(iteration) is not int or iteration < 1:
            raise ValueError("iteration must be a positive integer")
        if model.config.separate_iteration_norms and iteration > model.config.recurrent_iterations:
            raise ValueError("No normalization parameters for this iteration")
        self.step = iteration - 1
        self.model._parameters.clear()
        del self.model.stem
        self.model.patch_embed_norm = None
        self.model.rope = None
        for i in range(self.start):
            self.model.blocks[i] = nn.Identity()
        if model.config.separate_iteration_norms:
            self.model._config = replace(model.config, separate_iteration_norms=False)
            if self.step:
                for i in range(self.start, self.end):
                    slot = (self.step - 1) * model.config.recurrent_blocks + i - self.start
                    group = model.iteration_params[slot]
                    assert isinstance(group, nn.ParameterDict)
                    self.model.blocks[i] = _pass_block(model.get_block(i), group)

    def forward(
        self, state: Tensor, tables: tuple[Tensor | None, ...], conditioning: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        self.model._validate_conditioning(conditioning)
        if len(tables) != len(self.model.blocks) - self.start:
            raise ValueError("Expected one rotation entry per core and suffix block")
        cfg = self.model.config
        visual = state.shape[1] - self.model.prefix_length
        width = cfg.hidden_size // cfg.num_attention_heads
        expected = (
            (2, cfg.num_attention_heads, visual, width // 2) if cfg.rope_variant == "compass" else (2, visual, width)
        )
        for table in tables:
            if cfg.pos_enc == "rope":
                if table is None or table.shape != expected:
                    raise ValueError("Expected rotation tables matching the visual tokens and attention heads")
            elif table is not None:
                raise ValueError("Unexpected rotation table without RoPE")
        rotations = (None,) * self.start + tables
        state = self.model._run_blocks(state, rotations, self.start, self.end, self.step, conditioning)
        output = self.model._run_blocks(
            state,
            rotations,
            self.end,
            len(self.model.blocks),
            0,
            conditioning,
            depth_offset=self.step * self.model.config.recurrent_blocks,
        )
        return state, self.model.output_norm(output)
