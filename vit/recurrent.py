"""Exportable stages for downstream routing on unmasked dense inputs."""

from torch import Tensor, nn

from .vit import ViT


class _Stage(nn.Module):
    def __init__(self, model: ViT):
        super().__init__()
        if not model.config.recurrent_blocks or model.training:
            raise ValueError("Expected a recurrent ViT in evaluation mode")
        self.model = model
        self.end = model.config.depth - model.config.recurrent_suffix_blocks
        self.start = self.end - model.config.recurrent_blocks


class InitialEncoder(_Stage):
    """Run the stem and prefix once. Rotation tables are independent of batch size."""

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

    def forward(
        self, state: Tensor, tables: tuple[Tensor | None, ...], conditioning: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        self.model._validate_conditioning(conditioning)
        if len(tables) != len(self.model.blocks) - self.start:
            raise ValueError("Expected one rotation entry per core and suffix block")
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
