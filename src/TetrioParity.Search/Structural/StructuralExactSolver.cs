namespace TetrioParity.Search.Structural;

/// <summary>
/// Phase-5 structural orchestrator. It deliberately stops before NEXT/HOLD
/// ordering and SRS reachability; those proofs belong to phase 6.
/// </summary>
public sealed class StructuralExactSolver : IStructuralExactSolver
{
    private readonly LineFillExactCoverSolver _lineFillSolver;
    private readonly ScaffoldAndRoofSolver _scaffoldSolver;

    public StructuralExactSolver(
        LineFillExactCoverSolver? lineFillSolver = null,
        ScaffoldAndRoofSolver? scaffoldSolver = null)
    {
        _lineFillSolver = lineFillSolver ?? new LineFillExactCoverSolver();
        _scaffoldSolver = scaffoldSolver ?? new ScaffoldAndRoofSolver();
    }

    public StructuralSearchResult Solve(
        StructuralSearchRequest request,
        CancellationToken cancellationToken = default) => SolveLegacy(request, cancellationToken);

    public IStructuralSearchCursor CreateCursor(StructuralSearchRequest request) =>
        new ExactStructuralSearchCursor(request, _scaffoldSolver.RelevanceValidator);

    private StructuralSearchResult SolveLegacy(
        StructuralSearchRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var context = new StructuralSearchContext(
            request.Budget,
            cancellationToken);
        context.CheckCancellation();

        var setupPieces = request.Goal.PieceFlowPlan.Turns
            .Take(request.Goal.SetupPieceCount)
            .Select((turn, index) => new PieceOccurrence(index, turn.Piece))
            .ToArray();
        var catalog = new CanonicalPlacementCatalog(
            request.Board,
            request.Goal.Envelope,
            request.Goal.RequiredEmpty,
            context);
        var lineFills = _lineFillSolver.SolveCore(
            request.Board,
            request.Goal,
            setupPieces,
            context,
            catalog);
        var results = new Dictionary<string, StructuralConstruction>(StringComparer.Ordinal);
        foreach (var lineFill in lineFills)
        {
            context.CheckCancellation();
            if (context.IsStopped)
            {
                break;
            }

            var scaffold = request.RequireConstructionRelevance ? _scaffoldSolver :
                new ScaffoldAndRoofSolver(new ConstructionRelevanceValidator(requireMinimality: false));
            scaffold.SolveCore(
                request.Board,
                request.Goal,
                lineFill,
                setupPieces,
                context,
                results,
                catalog);
        }

        return new StructuralSearchResult(
            results.Values,
            context.StopReason,
            context.CreateDiagnostics());
    }
}
