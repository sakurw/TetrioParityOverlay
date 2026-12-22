// Threads of the queue-aware search. Parallel.For on the thread pool would run at normal priority next to the recognition.
using System.Collections.Concurrent;

namespace TetrioParity.ContinuationRuntime;

/// <summary>A few waiting threads below normal priority; the calling thread takes part, as with the default scheduler.</summary>
internal sealed class ContinuationThreads : TaskScheduler
{
    private const int Count = 8; // most threads of one search
    public static ContinuationThreads Shared { get; } = new();

    private readonly BlockingCollection<Task> _tasks = [];

    private ContinuationThreads()
    {
        for (var i = 0; i < Count; i++)
            new Thread(() => { foreach (var t in _tasks.GetConsumingEnumerable()) TryExecuteTask(t); })
                { IsBackground = true, Name = $"continuation-{i}", Priority = ThreadPriority.BelowNormal }.Start();
    }

    public static ParallelOptions Options(int threads, CancellationToken token) =>
        new() { MaxDegreeOfParallelism = threads, CancellationToken = token, TaskScheduler = Shared };

    public override int MaximumConcurrencyLevel => Count;
    protected override void QueueTask(Task task) => _tasks.Add(task);
    protected override bool TryExecuteTaskInline(Task task, bool queued) => !queued && TryExecuteTask(task);
    protected override IEnumerable<Task> GetScheduledTasks() => _tasks.ToArray();
}
