using MiniGPT.Api.Inference;

namespace MiniGPT.Tests;

/// <summary>End-to-end checks against the real exported ONNX model.</summary>
public class TextGeneratorTests : IDisposable
{
    private readonly GptModel _model = new(ModelFiles.Onnx, ModelConfig.Load(ModelFiles.Config));
    private readonly CharTokenizer _tokenizer = new(ModelFiles.Vocab);

    public void Dispose() => _model.Dispose();

    [Fact]
    public void Model_returns_one_logit_per_vocabulary_entry()
    {
        var logits = _model.LastLogits(_tokenizer.Encode("ROMEO:").ToArray());

        Assert.Equal(_tokenizer.VocabSize, logits.Length);
        Assert.All(logits, l => Assert.True(float.IsFinite(l)));
    }

    [Fact]
    public void A_prompt_longer_than_the_context_window_is_truncated_not_rejected()
    {
        var longPrompt = _tokenizer.Encode(new string('a', _model.Config.BlockSize * 2)).ToArray();

        var logits = _model.LastLogits(longPrompt);

        Assert.Equal(_tokenizer.VocabSize, logits.Length);
    }

    [Fact]
    public void An_empty_sequence_is_rejected()
    {
        Assert.Throws<ArgumentException>(() => _model.LastLogits(ReadOnlySpan<long>.Empty));
    }

    [Fact]
    public async Task Generation_keeps_the_prompt_and_adds_the_requested_number_of_tokens()
    {
        var generator = new TextGenerator(_model, _tokenizer);

        var text = await generator.GenerateAsync(new GenerateRequest("ROMEO:", MaxTokens: 20, Seed: 1));

        Assert.StartsWith("ROMEO:", text);
        Assert.Equal("ROMEO:".Length + 20, text.Length);
    }

    [Fact]
    public async Task The_same_seed_generates_the_same_text()
    {
        var generator = new TextGenerator(_model, _tokenizer);
        var request = new GenerateRequest("JULIET:", MaxTokens: 30, Seed: 123);

        Assert.Equal(await generator.GenerateAsync(request), await generator.GenerateAsync(request));
    }

    [Fact]
    public async Task An_empty_prompt_still_generates_text()
    {
        var generator = new TextGenerator(_model, _tokenizer);

        var text = await generator.GenerateAsync(new GenerateRequest("", MaxTokens: 10, Seed: 5));

        Assert.Equal(10, text.Length);
    }
}
