using MiniGPT.Api.Inference;

namespace MiniGPT.Tests;

public class CharTokenizerTests
{
    private readonly CharTokenizer _tokenizer = new(ModelFiles.Vocab);

    [Fact]
    public void Vocabulary_size_matches_the_exported_model()
    {
        Assert.Equal(ModelConfig.Load(ModelFiles.Config).VocabSize, _tokenizer.VocabSize);
    }

    [Theory]
    [InlineData("To be, or not to be")]
    [InlineData("ROMEO:\nBut, soft! what light through yonder window breaks?")]
    public void Decode_reverses_encode(string text)
    {
        Assert.Equal(text, _tokenizer.Decode(_tokenizer.Encode(text)));
    }

    [Fact]
    public void Characters_outside_the_vocabulary_are_skipped()
    {
        var ids = _tokenizer.Encode("a€b");

        Assert.Equal("ab", _tokenizer.Decode(ids));
    }

    [Fact]
    public void Every_id_is_inside_the_vocabulary()
    {
        var ids = _tokenizer.Encode("The quick brown fox jumps over the lazy dog.");

        Assert.All(ids, id => Assert.InRange(id, 0, _tokenizer.VocabSize - 1));
    }
}
