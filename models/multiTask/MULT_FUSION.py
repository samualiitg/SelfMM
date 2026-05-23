import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, context):
        # context = concatenated modalities
        attn_out, _ = self.attn(query, context, context)
        return self.norm(query + self.dropout(attn_out))


class MulTLayerSymmetric(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()

        # Cross-attention for each modality
        self.cross_text  = CrossModalAttention(d_model, nhead, dropout)
        self.cross_audio = CrossModalAttention(d_model, nhead, dropout)
        self.cross_video = CrossModalAttention(d_model, nhead, dropout)

        # Temporal self-attention
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def temporal_block(self, x):
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm(x + self.dropout(attn_out))

        ffn_out = self.ffn(x)
        x = self.ffn_norm(x + self.dropout(ffn_out))

        return x

    def forward(self, text, audio, video):
        # Create contexts
        context_t = torch.cat([audio, video], dim=1)
        context_a = torch.cat([text, video], dim=1)
        context_v = torch.cat([text, audio], dim=1)

        # Cross-modal attention
        text  = self.cross_text(text, context_t)
        audio = self.cross_audio(audio, context_a)
        video = self.cross_video(video, context_v)

        # Temporal modeling (independent per modality)
        text  = self.temporal_block(text)
        audio = self.temporal_block(audio)
        video = self.temporal_block(video)

        return text, audio, video


class MulTFusionSymmetric(nn.Module):
    def __init__(self, d_text, d_audio, d_video, d_model=256, nhead=4, layers=2):
        super().__init__()

        # Projection to shared space
        self.proj_text  = nn.Linear(d_text, d_model)
        self.proj_audio = nn.Linear(d_audio, d_model)
        self.proj_video = nn.Linear(d_video, d_model)

        # Stacked symmetric layers
        self.layers = nn.ModuleList([
            MulTLayerSymmetric(d_model, nhead) for _ in range(layers)
        ])

        # Fusion head (your original idea, now meaningful)
        self.post_fusion_dropout = nn.Dropout(0.1)
        self.post_fusion_layer_1 = nn.Linear(d_model * 3, d_model)
        self.post_fusion_layer_2 = nn.Linear(d_model, 1)

    def forward(self, text, audio, video):
        # Step 1: project to shared dimension
        text  = self.proj_text(text)
        audio = self.proj_audio(audio)
        video = self.proj_video(video)

        # Step 2: symmetric MulT layers
        for layer in self.layers:
            text, audio, video = layer(text, audio, video)

        # Step 3: pooling
        z_t = text.mean(dim=1)
        z_a = audio.mean(dim=1)
        z_v = video.mean(dim=1)

        # Step 4: fusion
        fusion_h = torch.cat([z_t, z_a, z_v], dim=-1)

        fusion_h = self.post_fusion_dropout(fusion_h)
        fusion_h = F.relu(self.post_fusion_layer_1(fusion_h))
        output = self.post_fusion_layer_2(fusion_h)

        return output, z_t, z_a, z_v