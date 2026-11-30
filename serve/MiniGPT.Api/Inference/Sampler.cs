namespace MiniGPT.Api.Inference;

/// <summary>Temperature + top-k sampling over a logits row, computed in double precision.</summary>
public static class Sampler
{
    public static int Sample(float[] logits, double temperature, int topK, Random rng)
    {
        var n = logits.Length;
        var scaled = new double[n];
        var t = Math.Max(temperature, 1e-6);
        for (var i = 0; i < n; i++) scaled[i] = logits[i] / t;

        // top-k: everything below the k-th largest logit gets probability 0
        if (topK > 0 && topK < n)
        {
            var kth = scaled.OrderByDescending(x => x).ElementAt(topK - 1);
            for (var i = 0; i < n; i++)
                if (scaled[i] < kth) scaled[i] = double.NegativeInfinity;
        }

        // softmax with max-subtraction for numerical stability
        var max = scaled.Max();
        var probs = new double[n];
        double sum = 0;
        for (var i = 0; i < n; i++)
        {
            probs[i] = double.IsNegativeInfinity(scaled[i]) ? 0 : Math.Exp(scaled[i] - max);
            sum += probs[i];
        }

        var r = rng.NextDouble() * sum;
        double acc = 0;
        for (var i = 0; i < n; i++)
        {
            acc += probs[i];
            if (r < acc) return i;
        }
        return n - 1;   // floating-point edge case
    }

    /// <summary>Greedy pick, useful for deterministic tests.</summary>
    public static int ArgMax(float[] logits)
    {
        var best = 0;
        for (var i = 1; i < logits.Length; i++)
            if (logits[i] > logits[best]) best = i;
        return best;
    }
}
