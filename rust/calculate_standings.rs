use std::collections::HashMap;
use std::env;
use std::error::Error;
use std::process;

struct Game {
    visitor: String,
    home: String,
    visitor_score: u32,
    home_score: u32,
}

#[derive(Default)]
struct Record {
    wins: u32,
    losses: u32,
}

fn parse_game_log(path: &str) -> Result<Vec<Game>, Box<dyn Error>> {
    let mut games = Vec::new();
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_path(path)?;

    for result in rdr.records() {
        let row = result?;

        let visitor = row.get(3).ok_or("missing visiting team")?.to_string();
        let home = row.get(6).ok_or("missing home team")?.to_string();
        let visitor_score: u32 = row.get(9).ok_or("missing visitor score")?.parse()?;
        let home_score: u32 = row.get(10).ok_or("missing home score")?.parse()?;

        games.push(Game { visitor, home, visitor_score, home_score });
    }

    Ok(games)
}

fn calculate_standings(games: &[Game]) -> Vec<(String, Record)> {
    let mut standings: HashMap<String, Record> = HashMap::new();

    for game in games {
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

fn main() {
    let path = env::args()
        .nth(1)
        .unwrap_or_else(|| "data/retrosheet_2022/gl1999.txt".to_string());

    let games = match parse_game_log(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(1);
        }
    };

    let teams = calculate_standings(&games);

    println!("{:<6} {:>4} {:>4} {:>7}", "Team", "W", "L", "Pct");
    println!("{}", "-".repeat(25));
    for (name, rec) in &teams {
        let pct = rec.wins as f64 / (rec.wins + rec.losses) as f64;
        println!("{:<6} {:>4} {:>4} {:>7.3}", name, rec.wins, rec.losses, pct);
    }
}
