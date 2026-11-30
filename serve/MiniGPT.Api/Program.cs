using System.Text;
using MiniGPT.Api.Inference;

var builder = WebApplication.CreateBuilder(args);

// ---- model files live next to the binary (copied by the csproj) ----
var modelDir = Path.Combine(AppContext.BaseDirectory, "model");
var config = ModelConfig.Load(Path.Combine(modelDir, "config.json"));

builder.Services.AddSingleton(config);
builder.Services.AddSingleton(new CharTokenizer(Path.Combine(modelDir, "vocab.json")));
builder.Services.AddSingleton(new GptModel(Path.Combine(modelDir, "minigpt.onnx"), config));
builder.Services.AddSingleton<TextGenerator>();

var app = builder.Build();

app.UseDefaultFiles();   // serves wwwroot/index.html at "/"
app.UseStaticFiles();

app.MapGet("/api/info", (ModelConfig cfg) => Results.Ok(new
{
    architecture = "decoder-only transformer (GPT), character-level",
    cfg.Layers, cfg.Heads, cfg.Embedding, cfg.BlockSize, cfg.VocabSize,
    parameters = cfg.Parameters,
    trainStep = cfg.TrainStep,
    valLoss = cfg.ValLoss,
    runtime = "ONNX Runtime " + typeof(Microsoft.ML.OnnxRuntime.InferenceSession).Assembly.GetName().Version,
}));

app.MapPost("/api/generate", async (GenerateRequest req, TextGenerator gen, CancellationToken ct) =>
{
    var text = await gen.GenerateAsync(req, ct);
    return Results.Ok(new { text });
});

// Server-Sent Events: one token per event, so the UI can render as it is generated.
app.MapGet("/api/generate/stream", async (
    HttpContext http, TextGenerator gen,
    string prompt = "", int maxTokens = 200, double temperature = 0.8, int topK = 40, int? seed = null) =>
{
    http.Response.Headers.ContentType = "text/event-stream";
    http.Response.Headers.CacheControl = "no-cache";
    var req = new GenerateRequest(prompt, maxTokens, temperature, topK, seed);
    await foreach (var piece in gen.StreamAsync(req, http.RequestAborted))
    {
        var payload = System.Text.Json.JsonSerializer.Serialize(piece);
        await http.Response.WriteAsync($"data: {payload}\n\n", Encoding.UTF8, http.RequestAborted);
        await http.Response.Body.FlushAsync(http.RequestAborted);
    }
    await http.Response.WriteAsync("event: done\ndata: {}\n\n", Encoding.UTF8, http.RequestAborted);
});

// Raw logits for the last position: used by train/parity_check.py to prove
// the C# path reproduces PyTorch exactly.
app.MapGet("/api/debug/logits", (string text, GptModel model, CharTokenizer tok) =>
{
    var ids = tok.Encode(text);
    if (ids.Count == 0) return Results.BadRequest("text has no in-vocabulary characters");
    return Results.Ok(new { ids, logits = model.LastLogits(ids.ToArray()) });
});

app.Run();
