use std::collections::HashMap;
use std::error::Error;
use std::process;

use clap::Parser;

#[allow(dead_code)]
struct Game {
    date: String,
    doubleheader_index: String,
    weekday: String,
    visitor: String,
    visitor_league: String,
    visitor_game_num: u32,
    home: String,
    home_league: String,
    home_game_num: u32,
    visitor_score: u32,
    home_score: u32,
    length_outs: Option<u32>,
    day_night: String,
    completion: String,
    forfeit: String,
}

#[derive(Default)]
struct Record {
    wins: u32,
    losses: u32,
}

fn field(row: &csv::StringRecord, idx: usize) -> String {
    row.get(idx).unwrap_or("").to_string()
}

fn parse_u32(row: &csv::StringRecord, idx: usize) -> Option<u32> {
    row.get(idx).and_then(|s| s.parse().ok())
}

fn parse_game_log(path: &str) -> Result<Vec<Game>, Box<dyn Error>> {
    let mut games = Vec::new();
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_path(path)?;

    for result in rdr.records() {
        let row = result?;

        games.push(Game {
            date: field(&row, 0),
            doubleheader_index: field(&row, 1),
            weekday: field(&row, 2),
            visitor: field(&row, 3),
            visitor_league: field(&row, 4),
            visitor_game_num: parse_u32(&row, 5).ok_or("missing visitor game num")?,
            home: field(&row, 6),
            home_league: field(&row, 7),
            home_game_num: parse_u32(&row, 8).ok_or("missing home game num")?,
            visitor_score: parse_u32(&row, 9).ok_or("missing visitor score")?,
            home_score: parse_u32(&row, 10).ok_or("missing home score")?,
            length_outs: parse_u32(&row, 11),
            day_night: field(&row, 12),
            completion: field(&row, 13),
            forfeit: field(&row, 14),
        });
    }

    Ok(games)
}

#[allow(dead_code)]
struct ScheduledGame {
    date: String,
    doubleheader_index: String,
    day_of_week: String,
    visitor: String,
    visitor_league: String,
    visitor_game_num: u32,
    home: String,
    home_league: String,
    home_game_num: u32,
    day_night: String,
    postponement: String,
    makeup_date: String,
}

#[allow(dead_code)]
fn parse_schedule(path: &str) -> Result<Vec<ScheduledGame>, Box<dyn Error>> {
    let mut games = Vec::new();
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_path(path)?;

    for result in rdr.records() {
        let row = result?;

        games.push(ScheduledGame {
            date: field(&row, 0),
            doubleheader_index: field(&row, 1),
            day_of_week: field(&row, 2),
            visitor: field(&row, 3),
            visitor_league: field(&row, 4),
            visitor_game_num: parse_u32(&row, 5).ok_or("missing visitor game num")?,
            home: field(&row, 6),
            home_league: field(&row, 7),
            home_game_num: parse_u32(&row, 8).ok_or("missing home game num")?,
            day_night: field(&row, 9),
            postponement: field(&row, 10),
            makeup_date: field(&row, 11),
        });
    }

    Ok(games)
}

fn calculate_standings(games: &[Game], through_date: Option<&str>) -> Vec<(String, Record)> {
    let mut standings: HashMap<String, Record> = HashMap::new();

    for game in games {
        if let Some(cutoff) = through_date {
            if game.date.as_str() > cutoff {
                continue;
            }
        }

        if game.visitor_score > game.home_score {
            standings.entry(game.visitor.clone()).or_default().wins += 1;
            standings.entry(game.home.clone()).or_default().losses += 1;
        } else if game.home_score > game.visitor_score {
            standings.entry(game.home.clone()).or_default().wins += 1;
            standings.entry(game.visitor.clone()).or_default().losses += 1;
        }
    }

    let mut teams: Vec<(String, Record)> = standings.into_iter().collect();
    teams.sort_by(|a, b| {
        let pct_a = a.1.wins as f64 / (a.1.wins + a.1.losses) as f64;
        let pct_b = b.1.wins as f64 / (b.1.wins + b.1.losses) as f64;
        pct_b.partial_cmp(&pct_a).unwrap()
    });

    teams
}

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
        Ok(g) => g,
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(1);
        }
    };

    let through_date = args.through.as_deref();
    let teams = calculate_standings(&games, through_date);

    if let Some(d) = through_date {
        println!("Standings through {d}:");
    }
    println!("{:<6} {:>4} {:>4} {:>7}", "Team", "W", "L", "Pct");
    println!("{}", "-".repeat(25));
    for (name, rec) in &teams {
        let pct = rec.wins as f64 / (rec.wins + rec.losses) as f64;
        println!("{:<6} {:>4} {:>4} {:>7.3}", name, rec.wins, rec.losses, pct);
    }
}
