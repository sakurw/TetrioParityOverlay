# Starts a command detached from the calling shell (created by WMI, no window) at below-normal priority.
# launch.ps1 <log> <ORDER_NET or -> <exe> <args...>
$log, $net, $exe, $rest = $args[0], $args[1], $args[2], $args[3..($args.Count - 1)]
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0; PriorityClass = [uint32]16384 }
$set = if ($net -ne '-') { "set ORDER_NET=$net&& " } else { '' }
$cmd = "cmd.exe /c `"$set`"$exe`" $($rest -join ' ') >> `"$log`" 2>&1`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = (Get-Location).Path; ProcessStartupInformation = $si }
"return $($r.ReturnValue) pid $($r.ProcessId)"
