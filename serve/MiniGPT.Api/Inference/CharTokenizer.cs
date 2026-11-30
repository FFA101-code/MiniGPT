using System.Text.Json;

namespace MiniGPT.Api.Inference;

/// <summary>
/// Character-level tokenizer. Reads the same vocab.json that the Python
/// training script wrote, so token ids match the exported ONNX model exactly.
/// </summary>
public sealed class CharTokenizer
{
    private readonly string[] _itos;
    private readonly Dictionary<char, int> _stoi;

    public int VocabSize => _itos.Length;

    public CharTokenizer(string vocabPath)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(vocabPath));
        _itos = doc.RootElement.GetProperty("itos")
            .EnumerateArray()
            .Select(e => e.GetString() ?? string.Empty)
            .ToArray();

        _stoi = new Dictionary<char, int>(_itos.Length);
        for (var i = 0; i < _itos.Length; i++)
        {
            if (_itos[i].Length == 1)
                _stoi[_itos[i][0]] = i;
        }
    }

    /// <summary>Encode text; characters outside the vocabulary are skipped.</summary>
    public List<long> Encode(string text)
    {
        var ids = new List<long>(text.Length);
        foreach (var ch in text)
        {
            if (_stoi.TryGetValue(ch, out var id))
                ids.Add(id);
        }
        return ids;
    }

    public string Decode(IEnumerable<long> ids)
        => string.Concat(ids.Select(id => _itos[(int)id]));

    public string Decode(long id) => _itos[(int)id];
}
