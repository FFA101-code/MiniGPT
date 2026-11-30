using System.Text.Json;
using System.Text.Json.Serialization;

namespace MiniGPT.Api.Inference;

/// <summary>Model hyper-parameters written by train/export_onnx.py.</summary>
public sealed record ModelConfig
{
    [JsonPropertyName("vocab_size")] public int VocabSize { get; init; }
    [JsonPropertyName("block_size")] public int BlockSize { get; init; }
    [JsonPropertyName("n_layer")] public int Layers { get; init; }
    [JsonPropertyName("n_head")] public int Heads { get; init; }
    [JsonPropertyName("n_embd")] public int Embedding { get; init; }
    [JsonPropertyName("n_params")] public long Parameters { get; init; }
    [JsonPropertyName("train_step")] public int? TrainStep { get; init; }
    [JsonPropertyName("val_loss")] public double? ValLoss { get; init; }

    public static ModelConfig Load(string path)
        => JsonSerializer.Deserialize<ModelConfig>(File.ReadAllText(path))
           ?? throw new InvalidOperationException($"Could not read model config at {path}");
}
