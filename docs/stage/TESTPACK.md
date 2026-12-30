# Test packaging checks (template): make a form survive the hidden test's data path. No logic change, no model runs.

Why: a hidden test often does not use the form's prepared data. For every test window it writes the raw history
(past plus known future rows, original columns only), runs the task's own preparation step on it, checks that the
resulting column lists (known / past / static) equal the ones the task was built with, then runs the recipe and the
forecast script. Any column the form added by hand is lost or makes the test fail ("the passport differs").
Changes made inside the forecast script on the window files survive.

1. The preparation step must produce exactly the form's data files and column lists by calling the form's own builder
   at its end (do not change the builder's logic or parameters). If the builder needs dates past the raw history,
   it takes them from what preparation writes for the future rows or from files already inside the task folder.
2. The preparation step may be copied alone into a temp folder and run there. Its import of the form's code must
   find the task folder through an environment variable or the working directory, not only through its own location.
   Test this by running it from a different folder.
3. Check: rebuild the data from raw on a copy and compare with the delivered data (byte-identical if possible).
   Simulate one test window from the last validation cut (raw history up to the cut plus the next `<HORIZON>`, raw
   columns only), run preparation into a temp task folder, confirm the column lists equal the delivered ones and the
   form's columns are filled for the future rows. Do the same with a synthetic window past `<HISTORY_END>`.
4. Keep the original archive, write the new one, and add `test_packaging` and `test_packaging_check` to
   `DELIVERY.json`.
