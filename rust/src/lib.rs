//! Shared Retrosheet parsers and standings helpers. Add more binaries under `src/bin/` that `use calculate_standings::…`.

use std::collections::HashMap;
use std::error::Error;
use std::fs::File;

use chrono::NaiveDate;
use csv::{ReaderBuilder, StringRecord};

/// Parse a Retrosheet date string (`yyyymmdd`, e.g. `19990701`).
pub fn parse_retrosheet_date(s: &str) -> Result<NaiveDate, Box<dyn Error>> {
    NaiveDate::parse_from_str(s, "%Y%m%d").map_err(|e| e.into())
}

/// Retrosheet completion field may include extra data after a comma; only the date prefix counts.
fn completion_date_from_info(s: &str) -> &str {
    s.split(',').next().unwrap_or("")
}

fn field(row: &StringRecord, idx: usize) -> String {
    row.get(idx).unwrap_or("").to_string()
}

fn parse_u32(row: &StringRecord, idx: usize) -> Option<u32> {
    row.get(idx).and_then(|s| s.parse().ok())
}

/// One row of a Retrosheet game log (`GL*.TXT`), first 15 columns (same subset as `mlb_standings.load_game_log`).
#[derive(Debug, Clone)]
pub struct LoggedGame {
    pub date: String,
    pub doubleheader_index: String,
    pub weekday: String,
    pub visitor: String,
    pub visitor_league: String,
    pub visitor_game_num: u32,
    pub home: String,
    pub home_league: String,
    pub home_game_num: u32,
    pub visitor_score: u32,
    pub home_score: u32,
    pub length_outs: Option<u32>,
    pub day_night: String,
    pub completion_date: String,
    pub forfeit: String,
}

#[derive(Debug, Clone)]
pub struct SeasonParameters {
    pub wild_card_count: u32,
    pub winners_per_division: u32,
    pub special_message: Option<String>,
    pub use_winning_percentage: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    HomeWon,
    VisitorWon,
    Tie,
}

#[derive(Debug, Clone)]
pub struct PlayedGame {
    pub completion_date: NaiveDate,
    pub home: String,
    pub visitor: String,
    pub outcome: Outcome,
}

pub struct UnplayedGame {
    pub home: String,
    pub visitor: String,
}

pub fn parse_game_log(path: &str) -> Result<Vec<LoggedGame>, Box<dyn Error>> {
    let mut games = Vec::new();
    let mut rdr = ReaderBuilder::new()
        .has_headers(false)
        .from_reader(File::open(path)?);

    for result in rdr.records() {
        let row = result?;

        games.push(LoggedGame {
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
            completion_date: completion_date_from_info(&field(&row, 13)).to_string(),
            forfeit: field(&row, 14),
        });
    }

    Ok(games)
}

/// One row of a Retrosheet schedule file (`YYYYSKED.TXT`). See <https://www.retrosheet.org/schedule/index.html>.
#[derive(Debug, Clone)]
pub struct ScheduledGame {
    pub date: String,
    pub doubleheader_index: String,
    pub day_of_week: String,
    pub visitor: String,
    pub visitor_league: String,
    pub visitor_game_num: u32,
    pub home: String,
    pub home_league: String,
    pub home_game_num: u32,
    pub day_night: String,
    pub postponement: String,
    pub makeup_date: String,
}

pub fn parse_schedule(path: &str) -> Result<Vec<ScheduledGame>, Box<dyn Error>> {
    let mut games = Vec::new();
    let mut rdr = ReaderBuilder::new()
        .has_headers(false)
        .from_reader(File::open(path)?);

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

/// One row of Retrosheet `CurrentNames.csv` (franchise / team nicknames over time).
///
/// Columns: franchise_id, team_id, league, division, city, nickname, secondary_nickname,
/// start_date, end_date, park_city, park_state. Dates are left as strings (e.g. `m/d/yyyy`);
/// empty fields are empty strings.
#[derive(Debug, Clone)]
pub struct NicknameRow {
    pub franchise_id: String,
    pub team_id: String,
    pub league: String,
    pub division: String,
    pub city: String,
    pub nickname: String,
    pub secondary_nickname: String,
    pub start_date: String,
    pub end_date: String,
    pub park_city: String,
    pub park_state: String,
}

pub fn parse_current_names(path: &str) -> Result<Vec<NicknameRow>, Box<dyn Error>> {
    let mut rows = Vec::new();
    let mut rdr = ReaderBuilder::new()
        .has_headers(false)
        .from_reader(File::open(path)?);

    for result in rdr.records() {
        let row = result?;
        if row.len() < 11 {
            return Err(
                format!("expected 11 columns in CurrentNames row, got {}", row.len()).into(),
            );
        }

        rows.push(NicknameRow {
            franchise_id: field(&row, 0),
            team_id: field(&row, 1),
            league: field(&row, 2),
            division: field(&row, 3),
            city: field(&row, 4),
            nickname: field(&row, 5),
            secondary_nickname: field(&row, 6),
            start_date: field(&row, 7),
            end_date: field(&row, 8),
            park_city: field(&row, 9),
            park_state: field(&row, 10),
        });
    }

    Ok(rows)
}

#[derive(Debug, Clone, Default)]
pub struct Record {
    pub wins: u32,
    pub losses: u32,
}

pub fn calculate_standings(
    games: &[PlayedGame],
    through_date: Option<NaiveDate>,
) -> Vec<(String, Record)> {
    let mut standings: HashMap<String, Record> = HashMap::new();

    for game in games {
        if let Some(cutoff) = through_date {
            if game.completion_date > cutoff {
                continue;
            }
        }

        if game.outcome == Outcome::HomeWon {
            standings.entry(game.home.clone()).or_default().wins += 1;
            standings.entry(game.visitor.clone()).or_default().losses += 1;
        } else if game.outcome == Outcome::VisitorWon {
            standings.entry(game.visitor.clone()).or_default().wins += 1;
            standings.entry(game.home.clone()).or_default().losses += 1;
        }
        // If all of these conditions fail it could be a tie so we just don't count it in the standings. We might want to do something with ties later on.
    }

    standings.into_iter().collect()
}

pub fn is_tiebreaker(game: &LoggedGame) -> bool {
    // THIS IS VERY BAD AND WILL BREAK
    (game.home_game_num > 162) || (game.visitor_game_num > 162)
}

pub fn game_log_to_played(game_log: &Vec<LoggedGame>) -> Vec<PlayedGame> {
    let mut played = Vec::new();
    for logged in game_log {
        if is_tiebreaker(logged) {
            continue;
        };

        let outcome = if logged.forfeit == "H" {
            Outcome::HomeWon
        } else if logged.forfeit == "V" {
            Outcome::VisitorWon
        } else if logged.visitor_score > logged.home_score {
            Outcome::VisitorWon
        } else if logged.home_score > logged.visitor_score {
            Outcome::HomeWon
        } else {
            Outcome::Tie
        };

        if outcome == Outcome::Tie {
            continue;
        }; // not sure about this
        let completion_date_str = if logged.completion_date.is_empty() {
            logged.date.as_str()
        } else {
            logged.completion_date.as_str()
        };
        let completion_date = parse_retrosheet_date(completion_date_str)
            .unwrap_or_else(|e| panic!("invalid completion date {completion_date_str:?}: {e}"));
        played.push(PlayedGame {
            completion_date,
            outcome: outcome,
            home: logged.home.clone(),
            visitor: logged.visitor.clone(),
        });
    }
    played
}

pub fn schedule_to_unplayed(schedule: &Vec<ScheduledGame>) -> Vec<UnplayedGame> {
    let mut unplayed = Vec::new();
    for scheduled in schedule {
        if scheduled.makeup_date.starts_with("not") || scheduled.postponement.contains("No makeup")
        {
            unplayed.push(UnplayedGame {
                home: scheduled.home.clone(),
                visitor: scheduled.visitor.clone(),
            });
        }
        // println!("there was a scheduled game with home team {0}", scheduled.home)
    }
    unplayed
}
pub fn retrosheet_to_played_unplayed(
    game_log: &Vec<LoggedGame>,
    schedule: &Vec<ScheduledGame>,
) -> (Vec<PlayedGame>, Vec<UnplayedGame>) {
    let played = game_log_to_played(&game_log);
    let unplayed = schedule_to_unplayed(&schedule);
    (played, unplayed)
}

pub struct TeamInfo {
    pub display_name: String,
    pub league: String,
    pub division: String,
}

pub fn teams_for_year(current_names: &Vec<NicknameRow>, year: &u32) -> HashMap<String, TeamInfo> {
    let mut teams: HashMap<String, TeamInfo> = HashMap::new();
    for row in current_names {
        if row.start_date != "" {
            let start_year = row
                .start_date
                .split('/')
                .last()
                .unwrap()
                .parse::<u32>()
                .unwrap();
            if start_year > *year {
                continue;
            };
        };
        if row.end_date != "" {
            let end_year = row
                .end_date
                .split('/')
                .last()
                .unwrap()
                .parse::<u32>()
                .unwrap();
            if end_year < *year {
                continue;
            };
        };
        if teams.contains_key(&row.team_id) {
            panic!("why are we definining {} twice?", row.team_id)
        }
        let display_name = format!("{} {}", row.city, row.nickname);
        teams.insert(
            row.team_id.clone(),
            TeamInfo {
                display_name: display_name,
                league: row.league.clone(),
                division: row.division.clone(),
            },
        );
    }
    teams
}

pub fn get_season_lengths(
    schedule: &Vec<ScheduledGame>,
    teams: &HashMap<String, TeamInfo>,
) -> HashMap<String, u32> {
    let mut games_by_team: HashMap<String, u32> = HashMap::new();
    for game in schedule.iter() {
        games_by_team
            .entry(game.home.clone())
            .and_modify(|count| *count += 1)
            .or_insert(1);
        games_by_team
            .entry(game.visitor.clone())
            .and_modify(|count| *count += 1)
            .or_insert(1);
    }
    let mut games_by_league: HashMap<String, u32> = HashMap::new();
    for (team, games) in games_by_team.iter() {
        let league = teams.get(team).unwrap().league.clone();
        match games_by_league.get(&league) {
            Some(league_games) => {
                if league_games != games {
                    panic!(
                        "Uh oh, some teams in the {} had {} games and others had {}.",
                        league, league_games, games
                    )
                }
            }
            None => {
                games_by_league.insert(league, *games);
            }
        }
    }
    games_by_league
}

#[derive(PartialEq)]
pub enum ContentionStatus {
    Ambiguous,
    InContention,
}

pub fn division_contenders(
    played: &Vec<PlayedGame>,
    unplayed: &Vec<UnplayedGame>,
    teams: &HashMap<String, TeamInfo>,
    season_parameters: &SeasonParameters,
    current_date: &NaiveDate,
) -> HashMap<String, ContentionStatus> {
    let mut contenders: HashMap<String, ContentionStatus> = HashMap::new();
    let current_standings = calculate_standings(played, Some(*current_date));
    contenders
}

pub fn run_1999() {
    let year = 1999;
    let game_log =
        parse_game_log(&format!("../non_git_data/retrosheet_2022/gl{year}.txt")).unwrap();
    let schedule =
        parse_schedule(&format!("../non_git_data/retrosheet_2022/{year}SKED.TXT")).unwrap();
    let current_names =
        parse_current_names("../non_git_data/retrosheet_2022/CurrentNames.csv").unwrap();
    let teams = teams_for_year(&current_names, &year);
    let params = SeasonParameters {
        winners_per_division: 1,
        wild_card_count: 1,
        special_message: None,
        use_winning_percentage: false,
    };
    if let Some(ref special_message) = params.special_message {
        println!("{}", special_message);
    }
    println!("This season has {} teams.", teams.len());
    println!(
        "The top {} teams from each division go to the postseason, plus {} wild cards.",
        params.winners_per_division, params.wild_card_count
    );
    let season_lengths = get_season_lengths(&schedule, &teams);
    for (league, games) in season_lengths.iter() {
        println!("The {league} has {games} games per team.");
    }
    let (played, unplayed) = retrosheet_to_played_unplayed(&game_log, &schedule);
    let max_date = played.iter().map(|g| g.completion_date).max().unwrap();
    let min_date = played.iter().map(|g| g.completion_date).min().unwrap();
    let mut current_date = max_date;
    let mut div_contenders: HashMap<String, ContentionStatus> = HashMap::new();
    let mut tomorrows_div_contenders: HashMap<String, ContentionStatus>;
    let mut tomorrows_standings: Vec<(String, Record)>;

    while (current_date >= min_date) && (div_contenders.len() < teams.len()) {
        println!("Starting analysis of {current_date:?}");
        let standings = calculate_standings(&played, Some(current_date));
        let max_wins: HashMap<String, u32> = if params.use_winning_percentage {
            panic!("use_winning_percentage doesn't work yet.")
        } else {
            standings
                .iter()
                .map(|(team, record)| {
                    let info = teams.get(team).unwrap();
                    let length = season_lengths.get(&info.league).unwrap();
                    let losses: u32 = record.losses;
                    (team.clone(), length - losses)
                })
                .collect()
        };
        let div_contenders =
            division_contenders(&played, &unplayed, &teams, &params, &current_date);
        current_date = current_date.pred_opt().unwrap();
    }
}
