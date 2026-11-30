#!/usr/bin/env bash
O=/root/p6-stage/raw-fp8/hostcheck
{ date -u; uptime; journalctl --list-boots --no-pager | tail -3; } > $O/boots.txt 2>&1
journalctl -b -1 --no-pager -n 40 > $O/prevboot-tail.txt 2>&1
journalctl -b -1 -k -p warning --no-pager | tail -60 > $O/prevboot-kernel-warn.txt 2>&1
journalctl -b -1 --no-pager --since "2026-11-30 12:20" | grep -i -E "mce|machine check|edac|hardware error|Xid|NVRM|thermal|throttl|watchdog|panic|power" | grep -v client/service.go > $O/prevboot-hw.txt 2>&1
journalctl -b 0 -k --no-pager > $O/thisboot-kernel.txt 2>&1
grep -i -E "mce|machine check|edac|hardware error|Xid|NVRM|bert|apei|ghes|panic|pstore|reset|watchdog" $O/thisboot-kernel.txt > $O/thisboot-hw.txt
{ ls -la /sys/fs/pstore/; ls -la /var/lib/systemd/pstore; } > $O/pstore.txt 2>&1
{ for f in /sys/devices/system/edac/mc/mc*/ce_count /sys/devices/system/edac/mc/mc*/ue_count; do echo "$f $(cat $f)"; done; } > $O/edac.txt 2>&1
{ which ras-mc-ctl mcelog sensors ipmitool; ls /sys/class/hwmon/*/name | while read n; do echo "$n $(cat $n)"; done; for t in /sys/class/hwmon/hwmon*/temp*_input; do echo "$t $(cat $t)"; done; } > $O/sensors.txt 2>&1
nvidia-smi -q > $O/nvidia-smi-q.txt 2>&1
nvidia-smi -q -d TEMPERATURE,POWER,CLOCK,PERFORMANCE > $O/nvidia-smi-tpc.txt 2>&1
cat /proc/cmdline > $O/cmdline.txt
bash /root/p6-stage/ckpt_check.sh $O/ckpt.txt > /dev/null 2>&1; echo "ckpt rc=$?" >> $O/ckpt.txt
echo done > $O/DONE
