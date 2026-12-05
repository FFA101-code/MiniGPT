using MiniGPT.Api.Inference;

namespace MiniGPT.Tests;

public class SamplerTests
{
    private static readonly float[] Logits = { 0.1f, 2.5f, -1.0f, 2.0f, 0.3f };

    [Fact]
    public void ArgMax_returns_the_largest_logit()
    {
        Assert.Equal(1, Sampler.ArgMax(Logits));
    }

    [Fact]
    public void Top_k_of_one_is_greedy()
    {
        var rng = new Random(1);

        for (var i = 0; i < 50; i++)
            Assert.Equal(1, Sampler.Sample(Logits, temperature: 1.0, topK: 1, rng));
    }

    [Fact]
    public void Top_k_never_picks_a_token_outside_the_k_best()
    {
        var rng = new Random(2);

        for (var i = 0; i < 500; i++)
            Assert.Contains(Sampler.Sample(Logits, temperature: 1.5, topK: 2, rng), new[] { 1, 3 });
    }

    [Fact]
    public void A_very_low_temperature_is_greedy()
    {
        var rng = new Random(3);

        for (var i = 0; i < 50; i++)
            Assert.Equal(1, Sampler.Sample(Logits, temperature: 0.0, topK: 0, rng));
    }

    [Fact]
    public void The_same_seed_gives_the_same_samples()
    {
        var a = Draw(new Random(42));
        var b = Draw(new Random(42));

        Assert.Equal(a, b);

        static int[] Draw(Random rng) =>
            Enumerable.Range(0, 100).Select(_ => Sampler.Sample(Logits, 1.0, 0, rng)).ToArray();
    }

    [Fact]
    public void Sampling_follows_the_softmax_distribution()
    {
        // Two equal logits: each should be drawn about half of the time.
        var rng = new Random(7);
        var logits = new[] { 1.0f, 1.0f };

        var ones = Enumerable.Range(0, 4000).Count(_ => Sampler.Sample(logits, 1.0, 0, rng) == 1);

        Assert.InRange(ones, 1800, 2200);
    }
}
