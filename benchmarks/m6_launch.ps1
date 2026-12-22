# Starts a python script of this folder as a detached, windowless process (created by WMI, so it does not belong to the
# calling shell and survives it). Usage: ./m6_launch.ps1 <python.exe> <log file> <script.py> [args...]
$py, $log, $rest = $args[0], $args[1], $args[2..($args.Count - 1)]
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$cmd = "cmd.exe /c `"`"$py`" -u $($rest -join ' ') >> `"$log`" 2>&1`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $PSScriptRoot; ProcessStartupInformation = $si }
"return $($r.ReturnValue) cmd pid $($r.ProcessId)"
