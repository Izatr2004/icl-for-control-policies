"""The numerical, single-action GPT-2 learner specified in the project handoff."""
import torch
from torch import nn
from transformers import GPT2Config, GPT2Model


class Learner(nn.Module):
    def __init__(self, state_dim, action_dim, width=256, layers=12, heads=8):
        super().__init__()
        config = GPT2Config(
            vocab_size=1, n_positions=1024, n_embd=width, n_layer=layers, n_head=heads,
            n_inner=4 * width, activation_function="gelu_new",
            resid_pdrop=0, embd_pdrop=0, attn_pdrop=0, layer_norm_epsilon=1e-5,
            initializer_range=0.02, scale_attn_weights=True,
            scale_attn_by_inverse_layer_idx=False, reorder_and_upcast_attn=False,
            add_cross_attention=False, use_cache=False, bos_token_id=None, eos_token_id=None,
        )
        self.backbone = GPT2Model(config)
        self.backbone.wte.weight.requires_grad_(False)
        self.state_encoder = nn.Linear(state_dim, width)
        self.action_encoder = nn.Linear(action_dim, width)
        self.action_head = nn.Linear(width, action_dim)
        for layer in (self.state_encoder, self.action_encoder, self.action_head):
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, states, actions, query):
        paired = torch.stack((self.state_encoder(states), self.action_encoder(actions)), dim=2)
        tokens = torch.cat((paired.flatten(1, 2), self.state_encoder(query).unsqueeze(1)), dim=1)
        if tokens.shape[1] > self.backbone.config.n_positions:
            raise ValueError("Support exceeds the positional budget")
        hidden = self.backbone(inputs_embeds=tokens).last_hidden_state
        return self.action_head(hidden[:, -1])

    def cache_context(self, states, actions):
        """Cache frozen demonstration tokens once for a closed-loop evaluation."""
        if not states.shape[1]:
            return None
        pairs = torch.stack((self.state_encoder(states), self.action_encoder(actions)), dim=2)
        return self.backbone(inputs_embeds=pairs.flatten(1, 2), use_cache=True).past_key_values

    def predict_query(self, cache, history_states, history_actions, query):
        pairs = torch.stack((self.state_encoder(history_states), self.action_encoder(history_actions)), dim=2)
        tokens = torch.cat((pairs.flatten(1, 2), self.state_encoder(query).unsqueeze(1)), dim=1)
        output = self.backbone(inputs_embeds=tokens, past_key_values=cache, use_cache=False)
        return self.action_head(output.last_hidden_state[:, -1])
