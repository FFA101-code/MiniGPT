namespace MiniGPT.Tests;

/// <summary>Finds the exported model that is checked in under serve/MiniGPT.Api/model.</summary>
internal static class ModelFiles
{
    private static readonly string Dir = Find();

    public static string Vocab => Path.Combine(Dir, "vocab.json");
    public static string Config => Path.Combine(Dir, "config.json");
    public static string Onnx => Path.Combine(Dir, "minigpt.onnx");

    private static string Find()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "MiniGPT.Api", "model");
            if (File.Exists(Path.Combine(candidate, "minigpt.onnx"))) return candidate;
        }
        throw new DirectoryNotFoundException("serve/MiniGPT.Api/model was not found above the test binaries.");
    }
}
