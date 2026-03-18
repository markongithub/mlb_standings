# mlb_standings
Figuring out when your favorite team got mathematically eliminated.

To run on a Retrosheet year, put the schedule AND game log in the `./data`
subdirectory. Yes, I agree that should be parameterized.

You also need [https://www.retrosheet.org/CurrentNames.csv](CurrentNames.csv) and [https://www.retrosheet.org/TEAMABR.TXT](TEAMABR.txt)

Then `run_one_year_retro.py ${YEAR}`.
