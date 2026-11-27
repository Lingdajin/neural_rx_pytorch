"""Joint 2x2 receiver with one frequency LSTM step per allocated RB."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .model import _as_complex, _nearest_distance


class RBLSTMReceiver(nn.Module):
    architecture = "rb_bilstm_v1"
    rb_width = 12

    def __init__(
        self,
        num_rx_antennas: int = 2,
        num_layers: int = 2,
        max_bits_per_symbol: int = 10,
        re_channels: int = 32,
        time_hidden: int = 16,
        rb_hidden: int = 32,
        decoder_channels: int = 64,
        condition_channels: int = 16,
        supported_qm: tuple[int, ...] | list[int] = (2, 4, 6, 8, 10),
    ) -> None:
        super().__init__()
        if (num_rx_antennas, num_layers) != (2, 2):
            raise ValueError("The RB LSTM receiver supports 2x2 MIMO.")
        if not supported_qm or any(
            q not in (2, 4, 6, 8, 10) or q > max_bits_per_symbol for q in supported_qm
        ):
            raise ValueError("Invalid supported_qm or max_bits_per_symbol.")
        self.max_bits_per_symbol = max_bits_per_symbol
        self.condition = nn.Sequential(nn.Linear(2, condition_channels), nn.SiLU())
        # RX I/Q (4), pilots (4), matched RX/pilots (8), masks (4),
        # per-layer time/frequency distances (4), normalized log noise (1).
        self.re_projection = nn.Sequential(
            nn.Linear(25 + condition_channels, re_channels), nn.SiLU()
        )
        self.time_lstm = nn.LSTM(re_channels, time_hidden, batch_first=True, bidirectional=True)
        self.rb_projection = nn.Linear(self.rb_width * 2 * time_hidden, 2 * rb_hidden)
        self.rb_lstm = nn.LSTM(2 * rb_hidden, rb_hidden, batch_first=True, bidirectional=True)
        self.offset_embedding = nn.Embedding(self.rb_width, 4)
        self.decoder = nn.Sequential(
            nn.Linear(re_channels + 2 * time_hidden + 2 * rb_hidden + 4, decoder_channels),
            nn.SiLU(),
        )
        self.symbol_head = nn.Linear(decoder_channels, num_layers * 3)
        self.channel_head = nn.Linear(decoder_channels, num_rx_antennas * num_layers * 2)
        self.bit_heads = nn.ModuleDict({
            str(q): nn.Linear(decoder_channels, num_layers * q) for q in supported_qm
        })

    def _decode_grid(
        self, rx: Tensor, dmrs: Tensor, pilots: Tensor, noise: Tensor,
        data: Tensor, qm: Tensor, rate: Tensor,
    ) -> dict[str, Tensor]:
        """Process a batch of real, equally sized allocations (no padded timesteps)."""
        batch, symbols, carriers = rx.shape[:3]
        if (data & pilots).any() or not pilots.any(dim=(1, 2)).all():
            raise ValueError("Each layer needs DM-RS pilots disjoint from its data REs.")
        occupied = (data | pilots).any(-1)
        power = rx.square().sum(-1).mean(-1)
        rms = ((power * occupied).sum((1, 2)) / occupied.sum((1, 2))).clamp_min(1e-8).sqrt()
        rx = rx / rms[:, None, None, None, None]
        dmrs = dmrs * pilots.unsqueeze(-1)
        rx_complex = _as_complex(rx.float())
        pilot_conjugate = _as_complex(dmrs.float()).conj()
        matched = rx_complex.unsqueeze(-1) * pilot_conjugate.unsqueeze(-2)
        time_dist, freq_dist = _nearest_distance(pilots)
        log_noise = (noise / rms.square()).clamp_min(1e-8).log().clamp(-20, 10)
        condition = self.condition(torch.stack((qm / self.max_bits_per_symbol, rate), dim=-1))
        evidence = torch.cat((
            rx.flatten(3), dmrs.flatten(3), torch.view_as_real(matched).flatten(3),
            pilots, data, time_dist, freq_dist,
            log_noise[:, None, None, None].expand(-1, symbols, carriers, -1),
            condition[:, None, None, :].expand(-1, symbols, carriers, -1),
        ), dim=-1)
        local = self.re_projection(evidence)

        # One temporal sequence per physical subcarrier, then one frequency
        # sequence per OFDM symbol. The ordered 12-tone block is a single step.
        time_input = local.transpose(1, 2).reshape(batch * carriers, symbols, -1)
        time_state, _ = self.time_lstm(time_input)
        temporal = time_state.reshape(batch, carriers, symbols, -1).transpose(1, 2)
        rbs = carriers // self.rb_width
        rb_input = self.rb_projection(temporal.reshape(batch * symbols, rbs, -1))
        rb_state, _ = self.rb_lstm(rb_input)
        rb_context = rb_state.reshape(batch, symbols, rbs, -1).repeat_interleave(self.rb_width, dim=2)
        offsets = torch.arange(carriers, device=rx.device) % self.rb_width
        position = self.offset_embedding(offsets).expand(batch, symbols, -1, -1)
        decoded = self.decoder(torch.cat((local, temporal, rb_context, position), dim=-1))

        grid = (batch, symbols, carriers)
        symbol = self.symbol_head(decoded).reshape(*grid, 2, 3)
        channel = self.channel_head(decoded).reshape(*grid, 2, 2, 2)
        logits = decoded.new_zeros((*grid, 2, self.max_bits_per_symbol))
        for order in qm.unique().tolist():
            if str(order) not in self.bit_heads:
                raise ValueError(f"Unsupported modulation order: {order}")
            selected = qm == order
            active_logits = self.bit_heads[str(order)](decoded[selected])
            logits[selected, ..., :order] = active_logits.unflatten(-1, (2, order))
        return {
            "equalized_symbols": symbol[..., :2] * data.unsqueeze(-1),
            "bit_logits": logits * data.unsqueeze(-1),
            "log_symbol_var": symbol[..., 2].clamp(-10, 6),
            "refined_channel": channel * rms[:, None, None, None, None, None],
        }

    def forward(
        self, rx_grid: Tensor, dmrs_grid: Tensor, dmrs_mask: Tensor, noise_var: Tensor,
        data_mask: Tensor, qm: Tensor, code_rate: Tensor, num_rbs: Tensor,
        num_symbols: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if rx_grid.ndim != 5 or rx_grid.shape[-2:] != (2, 2):
            raise ValueError("rx_grid must have shape [B,S,K,2,2].")
        if (dmrs_grid.shape != rx_grid.shape or data_mask.shape != rx_grid.shape[:-1]
                or dmrs_mask.shape != data_mask.shape):
            raise ValueError("RX, pilot and data grids must cover the same 2x2 allocation.")
        batch, symbols, carriers = rx_grid.shape[:3]
        if num_symbols is None:
            num_symbols = torch.full_like(num_rbs, symbols)
        if any(v.shape != (batch,) for v in (num_symbols, num_rbs, qm, code_rate, noise_var)):
            raise ValueError("Length and scheduling metadata must have one entry per sample.")
        groups: dict[tuple[int, int], list[int]] = {}
        for i, (s, n) in enumerate(torch.stack((num_symbols, num_rbs), 1).tolist()):
            k = self.rb_width * n
            if not (0 < s <= symbols and 0 < k <= carriers):
                raise ValueError("Allocation lengths must be positive and fit the input grid.")
            groups.setdefault((s, k), []).append(i)

        # Same-shape training batches take the direct path. For mixed batches
        # crop both axes before normalization, pilot distances or either BiLSTM.
        if (symbols, carriers) in groups and len(groups) == 1:
            return self._decode_grid(rx_grid, dmrs_grid, dmrs_mask.bool(), noise_var,
                                     data_mask.bool(), qm, code_rate)
        outputs: dict[str, Tensor] = {}
        for (s, k), indices in groups.items():
            cropped = self._decode_grid(
                rx_grid[indices, :s, :k], dmrs_grid[indices, :s, :k],
                dmrs_mask[indices, :s, :k].bool(), noise_var[indices],
                data_mask[indices, :s, :k].bool(), qm[indices], code_rate[indices],
            )
            for name, value in cropped.items():
                if name not in outputs:
                    outputs[name] = value.new_zeros((batch, symbols, carriers, *value.shape[3:]))
                outputs[name][indices, :s, :k] = value
        return outputs
