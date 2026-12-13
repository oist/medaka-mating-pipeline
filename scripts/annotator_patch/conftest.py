# The files under integrated/tests/ are command-line test scripts (run_tests.bat
# passes the annotator, a seed .slp and a bundle directory as argv). They are
# not pytest modules, so keep pytest from collecting them.
collect_ignore_glob = ["integrated/tests/*"]
