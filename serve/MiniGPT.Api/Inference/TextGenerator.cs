using System.Runtime.CompilerServices;

namespace MiniGPT.Api.Inference;

public sealed record GenerateRequest(
    string Prompt,
    int MaxTokens = 200,
    double Temperature = 0.8,
    int TopK = 40,
    int? Seed = null);

/// <summary>Autoregressive decoding loop: encode prompt, predict next char, append, repeat.</summary>
public sealed class TextGenerator(GptModel model, CharTokenizer tokenizer)
{
    private const int MaxTokensCap = 1000;

    public async IAsyncEnumerable<string> StreamAsync(
        GenerateRequest req, [EnumeratorCancellation] CancellationToken ct = default)
    {
        var ids = tokenizer.Encode(req.Prompt);
        if (ids.Count == 0)
            ids.Add(tokenizer.Encode("\n").FirstOrDefault());   // empty prompt -> start from newline

        var rng = req.Seed is { } s ? new Random(s) : Random.Shared;
        var max = Math.Clamp(req.MaxTokens, 1, MaxTokensCap);

        for (var i = 0; i < max && !ct.IsCancellationRequested; i++)
        {
            // Run inference off the request thread so streaming stays responsive.
            var logits = await Task.Run(() => model.LastLogits(ids.ToArray()), ct);
            var next = Sampler.Sample(logits, req.Temperature, req.TopK, rng);
            ids.Add(next);
            yield return tokenizer.Decode(next);
        }
    }

    public async Task<string> GenerateAsync(GenerateRequest req, CancellationToken ct = default)
    {
        var sb = new System.Text.StringBuilder(req.Prompt);
        await foreach (var piece in StreamAsync(req, ct))
            sb.Append(piece);
        return sb.ToString();
    }
}
