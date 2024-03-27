# Testing

tmol uses the pytest framework.

## Running tests

pytest tmol/tests/score/ref/test_ref_energy_term.py -s -k test_name_substring

-s keeps pytest from capturing your stdout stream, so that you can see any debug print statements that you might have put in.
-k runs tests within the file that contain the substring that follows. Use this if you want to only run a specific test

## Writing Tests

Tests are contained in the tmol/tests/ subdirectory. Edit or create a file to add your tests.

The actual tests are functions in these files that start with 'test_'. Pytest will consider any functions with this prefix as tests, including functions inside class definitions. 

Pytest 'fixtures' can be used to supply input to your tests. For example, the 'ubq_res' fixture gives you access to the ubiquitin PDB, and the 'default_database' fixture gives you the tmol database.

## Benchmarking