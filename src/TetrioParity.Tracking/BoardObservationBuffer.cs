using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using static TetrioParity.Tracking.BoardVisualLineage;

namespace TetrioParity.Tracking;

/// <summary>Owns ordered, revision-deduplicated observations while commit policy remains in the gate.</summary>
internal sealed class BoardObservationBuffer
{
    private readonly List<BoardObservation> _observations = [];

    internal int Count => _observations.Count;

    internal BoardObservation Peek() => _observations[0];

    internal void RemoveFirst() => _observations.RemoveAt(0);

    internal void Clear() => _observations.Clear();

    internal void DiscardThrough(BoardObservation committed) =>
        _observations.RemoveAll(buffered =>
            committed.BoardRevision > 0 && buffered.BoardRevision > 0
                ? buffered.BoardRevision <= committed.BoardRevision
                : buffered.TimestampTicks <= committed.TimestampTicks);

    internal void AddOrdered(BoardObservation observation)
    {
        if (observation.BoardRevision > 0)
        {
            var duplicate = _observations.FindIndex(
                buffered => buffered.BoardRevision == observation.BoardRevision);
            if (duplicate >= 0)
            {
                if (observation.TimestampTicks >= _observations[duplicate].TimestampTicks)
                {
                    _observations[duplicate] = observation;
                }

                return;
            }
        }

        var insertionIndex = _observations.FindIndex(
            buffered => CompareObservationOrder(observation, buffered) < 0);
        if (insertionIndex < 0)
        {
            _observations.Add(observation);
        }
        else
        {
            _observations.Insert(insertionIndex, observation);
        }
    }

}
