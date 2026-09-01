using System.Collections.ObjectModel;
using TetrioParity.Vision.Color;

namespace TetrioParity.Vision.Profiles;

/// <summary>Robust color prototypes and texture spread for one piece.</summary>
public sealed class PieceColorModel
{
    private readonly OklabColor[] _prototypes;
    private readonly ReadOnlyCollection<OklabColor> _readOnlyPrototypes;

    internal PieceColorModel(
        TetrominoKind kind,
        OklabColor representative,
        OklabColor[] prototypes,
        float dispersion,
        int sourceSampleCount)
    {
        Kind = kind;
        Representative = representative;
        _prototypes = (OklabColor[])prototypes.Clone();
        _readOnlyPrototypes = Array.AsReadOnly(_prototypes);
        Dispersion = dispersion;
        SourceSampleCount = sourceSampleCount;
    }

    public TetrominoKind Kind { get; }

    public OklabColor Representative { get; }

    public IReadOnlyList<OklabColor> Prototypes => _readOnlyPrototypes;

    /// <summary>90th percentile distance from retained atlas pixels to their nearest prototype.</summary>
    public float Dispersion { get; }

    public int SourceSampleCount { get; }

    internal ReadOnlySpan<OklabColor> PrototypeSpan => _prototypes;
}

/// <summary>A complete, immutable seven-piece color profile.</summary>
public sealed class MinoColorProfile
{
    private readonly PieceColorModel[] _models;
    private readonly ReadOnlyCollection<PieceColorModel> _readOnlyModels;

    internal MinoColorProfile(string profileId, PieceColorModel[] models, float minimumSeparation)
    {
        ProfileId = profileId;
        _models = (PieceColorModel[])models.Clone();
        _readOnlyModels = Array.AsReadOnly(_models);
        MinimumSeparation = minimumSeparation;
    }

    public string ProfileId { get; }

    public IReadOnlyList<PieceColorModel> Models => _readOnlyModels;

    /// <summary>Smallest weighted OKLab distance between two representative piece colors.</summary>
    public float MinimumSeparation { get; }

    public PieceColorModel GetModel(TetrominoKind kind) =>
        _models[kind.ToProfileIndex()];

    internal PieceColorModel GetModel(int profileIndex) => _models[profileIndex];
}
