using Microsoft.Maui.Storage;
using Microsoft.ML.OnnxRuntime;
using MobileI2VConsole.Models;
using System.Collections.Concurrent;

namespace MobileI2VConsole.Services;

/// <summary>Installs packaged ONNX models and manages their inference sessions.</summary>
public class ModelManagerService : IModelManager, IDisposable
{
    private readonly IFileService _fileService;
    private readonly ConcurrentDictionary<string, InferenceSession> _sessions = new();
    private readonly ConcurrentDictionary<string, ModelStatus> _status = new();
    private OrtEnv? _ortEnv;

    private static readonly string[] ModelNames =
    {
        "vae_encoder.onnx", "qwen2_encoder.onnx",
        "mobilei2v_unet.onnx", "turbo_vaed.onnx"
    };

    public ModelManagerService(IFileService fileService)
    {
        _fileService = fileService;
        var dir = _fileService.GetModelsDirectory();
        foreach (var name in ModelNames)
        {
            var path = Path.Combine(dir, name);
            var exists = File.Exists(path) && new FileInfo(path).Length > 0;
            _status[name] = new ModelStatus
            {
                ModelName = name,
                DownloadProgress = exists ? 1.0 : 0.0,
                IsDownloaded = exists,
                IsLoaded = false
            };
        }
    }

    /// <summary>
    /// Installs ONNX files bundled under Resources/Raw/models.
    /// Source checkpoints are not ONNX files and cannot be downloaded as these assets.
    /// </summary>
    public async Task<bool> DownloadModelsAsync(IProgress<ModelStatus>? progress, CancellationToken ct)
    {
        await _fileService.InitializeAsync();
        var dir = _fileService.GetModelsDirectory();
        var allReady = true;

        foreach (var name in ModelNames)
        {
            ct.ThrowIfCancellationRequested();
            var target = Path.Combine(dir, name);
            string? installError = null;
            if (!File.Exists(target) || new FileInfo(target).Length == 0)
            {
                var temporary = target + ".installing";
                try
                {
                    if (File.Exists(temporary)) File.Delete(temporary);
                    if (await FileSystem.AppPackageFileExistsAsync($"models/{name}"))
                    {
                        using var source = await FileSystem.OpenAppPackageFileAsync($"models/{name}");
                        using (var destination = new FileStream(
                            temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                        {
                            await source.CopyToAsync(destination, ct);
                            await destination.FlushAsync(ct);
                        }

                        if (!File.Exists(temporary) || new FileInfo(temporary).Length == 0)
                            throw new IOException($"Packaged model {name} is empty.");

                        File.Move(temporary, target, overwrite: true);
                    }
                }
                catch (FileNotFoundException) { }
                catch (OperationCanceledException)
                {
                    try { if (File.Exists(temporary)) File.Delete(temporary); } catch { }
                    throw;
                }
                catch (Exception ex)
                {
                    installError = $"Could not install {name}: {ex.Message}";
                    try { if (File.Exists(temporary)) File.Delete(temporary); } catch { }
                }
            }

            var ready = File.Exists(target) && new FileInfo(target).Length > 0;
            var status = _status[name] with
            {
                IsDownloaded = ready,
                DownloadProgress = ready ? 1.0 : 0.0,
                ErrorMessage = ready ? null : installError ??
                    $"Missing {name}. Convert the source checkpoints to ONNX and bundle it in Resources/Raw/models/."
            };
            _status[name] = status;
            progress?.Report(status);
            if (!ready) allReady = false;
        }

        return allReady;
    }

    public async Task<bool> LoadModelAsync(string modelName, CancellationToken ct)
    {
        if (_sessions.ContainsKey(modelName)) return true;
        var modelPath = await GetModelPathAsync(modelName);
        ct.ThrowIfCancellationRequested();

        if (_ortEnv == null || _ortEnv.IsInvalid) _ortEnv = OrtEnv.Instance();
        using var opts = new SessionOptions();
        try { opts.AppendExecutionProvider_Nnapi(0); } catch { /* CPU fallback */ }

        var session = new InferenceSession(modelPath, opts);
        try { _ = session.InputMetadata; }
        catch
        {
            session.Dispose();
            try { File.Delete(modelPath); } catch { }
            if (_status.TryGetValue(modelName, out var status))
                _status[modelName] = status with { IsLoaded = false, IsDownloaded = false };
            return false;
        }

        _sessions[modelName] = session;
        if (_status.TryGetValue(modelName, out var current))
            _status[modelName] = current with { IsLoaded = true };
        return true;
    }

    public Task UnloadModelAsync(string modelName)
    {
        if (_sessions.TryRemove(modelName, out var session))
        {
            session.Dispose();
            if (_status.TryGetValue(modelName, out var current))
                _status[modelName] = current with { IsLoaded = false };
        }
        return Task.CompletedTask;
    }

    public bool IsModelDownloaded(string modelName) =>
        _status.TryGetValue(modelName, out var status) && status.IsDownloaded;

    public bool IsModelLoaded(string modelName) =>
        _status.TryGetValue(modelName, out var status) && status.IsLoaded;

    public bool TryGetSession(string modelName, out InferenceSession session) =>
        _sessions.TryGetValue(modelName, out session!);

    public async Task<string> GetModelPathAsync(string modelName)
    {
        await _fileService.InitializeAsync();
        var path = Path.Combine(_fileService.GetModelsDirectory(), modelName);
        if (!File.Exists(path) || new FileInfo(path).Length == 0)
            throw new FileNotFoundException($"Required ONNX model is missing: {modelName}", path);
        return path;
    }

    public string GetModelPath(string modelName) =>
        Path.Combine(_fileService.GetModelsDirectory(), modelName);

    public IReadOnlyList<ModelStatus> GetAllStatus() =>
        ModelNames.Select(name => _status[name]).ToList().AsReadOnly();

    public async Task ClearCacheAsync()
    {
        foreach (var name in ModelNames) await UnloadModelAsync(name);
        var dir = _fileService.GetModelsDirectory();
        if (Directory.Exists(dir))
            foreach (var file in Directory.GetFiles(dir))
                try { File.Delete(file); } catch { }
        foreach (var name in ModelNames)
            _status[name] = _status[name] with { IsDownloaded = false, DownloadProgress = 0, IsLoaded = false };
    }

    public void Dispose()
    {
        foreach (var session in _sessions.Values) session.Dispose();
        _sessions.Clear();
    }
}