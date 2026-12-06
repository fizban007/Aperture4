"""Write a legacy 4x2 snapshot, restart weighted, and restart uniform again."""
import pathlib
import subprocess
import sys

exe, launcher, flag, *extra = sys.argv[1:]
for name, src, dst, ranks, cuts in [
    ("legacy", "", "legacy.h5", [4,2], ""),
    ("weighted", "legacy.h5", "weighted.h5", [4,2], "radial_cuts = [0,20,56,84,128]"),
    ("restored", "weighted.h5", "", [4,2], ""),
    ("reshaped", "legacy.h5", "", [2,4],
     "radial_cuts = [0,48,128]\nrestart_ranks = [4,2]"),
]:
    config = pathlib.Path(name + ".toml")
    config.write_text(f'''N = [128,32]
ranks = {ranks}
guard = [2,2]
size = [4.0,3.0]
lower = [0.0,0.0]
periodic_boundary = [true,true]
downsample = 4
log_level = 1
ptc_buffer_size = 128
ph_buffer_size = 128
ptc_segment_size = 128
dt = 0.001
output_dir = "Data_{name}"
input_fixture = "{src}"
output_fixture = "{dst}"
{cuts}
''')
    subprocess.run([launcher, flag, "8", *extra, exe, "-c", str(config)], check=True)
