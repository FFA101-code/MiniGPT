using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace MiniGPT.Api.Inference;

/// <summary>
/// Thin wrapper over an ONNX Runtime session for the exported GPT.
/// Input  "input_ids" : int64 [batch, seq]
/// Output "logits"    : float [batch, seq, vocab]
/// InferenceSession.Run is thread-safe, so one instance serves all requests.
/// </summary>
public sealed class GptModel : IDisposable
{
    private readonly InferenceSession _session;

    public ModelConfig Config { get; }

    public GptModel(string onnxPath, ModelConfig config)
    {
        Config = config;
        var options = new Microsoft.ML.OnnxRuntime.SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = Math.Max(1, Environment.ProcessorCount / 2),
        };
        _session = new InferenceSession(onnxPath, options);
    }

    /// <summary>Run the model on one sequence and return the logits for the last position.</summary>
    public float[] LastLogits(ReadOnlySpan<long> ids)
    {
        if (ids.Length == 0) throw new ArgumentException("sequence must not be empty", nameof(ids));
        if (ids.Length > Config.BlockSize)
            ids = ids[^Config.BlockSize..];           // keep only the most recent block_size tokens

        var input = new DenseTensor<long>(ids.ToArray(), new[] { 1, ids.Length });
        using var results = _session.Run(new[] { NamedOnnxValue.CreateFromTensor("input_ids", input) });

        var logits = results.First().AsTensor<float>();    // [1, seq, vocab]
        var vocab = logits.Dimensions[2];
        var last = ids.Length - 1;
        var row = new float[vocab];
        for (var v = 0; v < vocab; v++)
            row[v] = logits[0, last, v];
        return row;
    }

    public void Dispose() => _session.Dispose();
}
