use std::process;

use clap::Parser;
use mlb_standings::{calculate_standings, game_log_to_played, parse_game_log};

#[derive(Parser)]
#[command(about = "Compute W/L standings from a Retrosheet game log (GL*.TXT).")]
struct Args {
    /// Path to the game log CSV (e.g. data/retrosheet_2022/gl1999.txt)
    #[arg(long, short = 'g', default_value = "data/retrosheet_2022/gl1999.txt")]
    game_log: String,

    /// Only count games on or before this date (yyyymmdd, e.g. 19990701)
    #[arg(long, short = 't')]
    through: Option<String>,
}

fn main() {
    let args = Args::parse();

    let games = match parse_game_log(&args.game_log) {
        Ok(g) => game_log_to_played(&g),
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(1);
        }
    };

    let through_date = args.through.as_deref();
    let standings = calculate_standings(&games, through_date);

    if let Some(d) = through_date {
        println!("Standings through {d}:");
    }
    println!("{:<6} {:>4} {:>4} {:>7}", "Team", "W", "L", "Pct");
    println!("{}", "-".repeat(25));
    for (name, rec) in &standings {
        let pct = rec.wins as f64 / (rec.wins + rec.losses) as f64;
        println!("{:<6} {:>4} {:>4} {:>7.3}", name, rec.wins, rec.losses, pct);
    }
}
