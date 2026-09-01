using TetrioParity.Core.Domain;

namespace TetrioParity.Core.Analysis;

public interface IAxisSelector
{
    int Select(BoardSnapshot board);
}
