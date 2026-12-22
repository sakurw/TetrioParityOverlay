"""Runs the lines of results/m2/strong-play/jobs.txt one after another (each line = arguments of strong_play.py, or
"report ..." = arguments of strong_play_report.py). The file is read again after every job, so lines can be added while it runs.
A job that fails (another process on the shared card crashed the driver) is tried again up to 5 times; finished files are
skipped by the job itself, so nothing is computed twice. Ends when every line is done or the STOP file exists.
Start (no window): Start-Process <venv python> 'strong_play_queue.py' -WorkingDirectory <benchmarks> -WindowStyle Hidden"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "results", "m2", "strong-play")
JOBS, STOP, PID = os.path.join(D, "jobs.txt"), os.path.join(D, "STOP"), os.path.join(D, "queue.pid")
log = open(os.path.join(D, "queue.log"), "a", encoding="utf-8", buffering=1)
open(PID, "w").write(str(os.getpid()))
done, tries, idle = set(), {}, 0
while not os.path.exists(STOP):
    lines = [x.strip() for x in open(JOBS, encoding="utf-8") if x.strip() and not x.startswith("#")]
    todo = [x for x in lines if x not in done]
    if not todo:
        idle += 1
        if idle > 480:                                    # two hours without new lines
            break
        time.sleep(15)
        continue
    idle, job = 0, todo[0]
    print(time.strftime("%m-%d %H:%M"), "start", job, file=log)
    script = "strong_play_report.py" if job.startswith("report") else "strong_play.py"
    r = subprocess.run([sys.executable, "-u", script, *job.split()], cwd=HERE, stdout=log, stderr=log,
                       creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    if r.returncode == 0:
        done.add(job)
    else:
        tries[job] = tries.get(job, 0) + 1
        print("exit", r.returncode, "try", tries[job], file=log)
        if tries[job] >= 5:
            done.add(job)
        time.sleep(20)
print(time.strftime("%m-%d %H:%M"), "queue ends", file=log)
os.remove(PID)
