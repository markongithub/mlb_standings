//! Shared Retrosheet parsers and standings helpers. Add more binaries under `src/bin/` that `use calculate_standings::…`.

pub mod flow_network;

use chrono::NaiveDate;
use csv::{ReaderBuilder, StringRecord};
use flow_network::edmonds_karp_for_last_slot;
use itertools::Itertools;
use std::collections::HashMap;
use std::collections::HashSet;
use std::error::Error;
use std::fs::File;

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
    pub wild_card_count: usize,
    pub winners_per_division: usize,
    pub special_message: Option<String>,
    pub use_winning_percentage: bool,
    pub ties_ok: bool,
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

        let logged_game = LoggedGame {
            date: field(&row, 0),
            doubleheader_index: field(&row, 1),
            weekday: field(&row, 2),
            visitor: field(&row, 3),
            visitor_league: field(&row, 4),
            visitor_game_num: parse_u32(&row, 5)
                .ok_or(format!("missing visitor game num in row {:?}", row))?,
            home: field(&row, 6),
            home_league: field(&row, 7),
            home_game_num: parse_u32(&row, 8).ok_or("missing home game num")?,
            visitor_score: parse_u32(&row, 9).ok_or("missing visitor score")?,
            home_score: parse_u32(&row, 10).ok_or("missing home score")?,
            length_outs: parse_u32(&row, 11),
            day_night: field(&row, 12),
            completion_date: completion_date_from_info(&field(&row, 13)).to_string(),
            forfeit: field(&row, 14),
        };
        // if logged_game.visitor == "HOU" || logged_game.home == "HOU" {
        //     println!(
        //         "debug: HOU had a game on {} or {}",
        //         logged_game.date, logged_game.completion_date
        //     );
        // }
        games.push(logged_game);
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

pub fn parse_schedule(path: &str, has_headers: bool) -> Result<Vec<ScheduledGame>, Box<dyn Error>> {
    let mut games = Vec::new();
    let mut rdr = ReaderBuilder::new()
        .has_headers(has_headers)
        .from_reader(File::open(path)?);

    println!("debug: Iterating through schedule records...");
    for result in rdr.records() {
        if let Ok(row) = result {
            games.push(ScheduledGame {
                date: field(&row, 0),
                doubleheader_index: field(&row, 1),
                day_of_week: field(&row, 2),
                visitor: field(&row, 3),
                visitor_league: field(&row, 4),
                visitor_game_num: parse_u32(&row, 5)
                    .ok_or(format!("missing visitor game num in row {:?}", row))?,
                home: field(&row, 6),
                home_league: field(&row, 7),
                home_game_num: parse_u32(&row, 8).ok_or("missing home game num")?,
                day_night: field(&row, 9),
                postponement: field(&row, 10),
                makeup_date: field(&row, 11),
            });
        }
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
    teams: Option<&HashMap<String, TeamInfo>>,
) -> HashMap<String, Record> {
    let mut standings: HashMap<String, Record> = HashMap::new();

    if let Some(teams) = teams {
        for (team, _info) in teams.iter() {
            standings.insert(team.clone(), Record { wins: 0, losses: 0 });
        }
    }
    for game in games {
        if let Some(cutoff) = through_date {
            if game.completion_date > cutoff {
                // println!(
                //     "debug: Skipping the {}-{} game on {} because that's after the cutoff.",
                //     game.visitor, game.home, game.completion_date
                // );
                continue;
            }
        }
        // println!(
        //     "debug: We should count the {}-{} game on {}.",
        //     game.visitor, game.home, game.completion_date
        // );
        if game.outcome == Outcome::HomeWon {
            standings.entry(game.home.clone()).or_default().wins += 1;
            standings.entry(game.visitor.clone()).or_default().losses += 1;
        } else if game.outcome == Outcome::VisitorWon {
            standings.entry(game.visitor.clone()).or_default().wins += 1;
            standings.entry(game.home.clone()).or_default().losses += 1;
        }
        // let debug_team = "HOU";
        // if game.home == debug_team || game.visitor == debug_team {
        //     println!(
        //         "debug: After the game on {}, {} is {}-{}",
        //         game.completion_date,
        //         debug_team,
        //         standings[debug_team].wins,
        //         standings[debug_team].losses
        //     );
        // }
        // If all of these conditions fail it could be a tie so we just don't count it in the standings. We might want to do something with ties later on.
    }

    standings
}

pub fn is_tiebreaker(year: &u32, game: &LoggedGame) -> bool {
    let max_games_by_year_and_home_team = [
        (1946, "SLN", 154),
        (1948, "BOS", 154),
        (1951, "NY1", 154),
        (1959, "LAN", 154),
        (1962, "SFN", 162),
        (1978, "NYA", 162),
        (1980, "HOU", 162),
        (1995, "CAL", 144),
        (1998, "SFN", 162),
        (1999, "NYN", 162),
        (2007, "SDN", 162),
        (2008, "CHA", 162),
        (2009, "DET", 162),
        (2013, "TBA", 162),
        (2018, "MIL", 162),
        (2018, "COL", 162),
    ];
    for (tb_year, tb_team, max_game) in max_games_by_year_and_home_team {
        if tb_year == *year && (game.home == tb_team || game.visitor == tb_team) {
            return (game.home_game_num > max_game) || (game.visitor_game_num > max_game);
        }
    }
    false
}

pub fn game_log_to_played(year: &u32, game_log: &Vec<LoggedGame>) -> Vec<PlayedGame> {
    let mut played = Vec::new();
    for logged in game_log {
        if is_tiebreaker(year, logged) {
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
    year: &u32,
    game_log: &Vec<LoggedGame>,
    schedule: &Vec<ScheduledGame>,
) -> (Vec<PlayedGame>, Vec<UnplayedGame>) {
    let played = game_log_to_played(year, &game_log);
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
                division: format!("{}{}", row.league, row.division),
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
                        "Uh oh, some teams in the {} had {} scheduled games and others had {}.",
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

#[derive(PartialEq, Debug, Clone)]
pub enum ContentionStatus {
    Ambiguous,
    InContention,
}

pub fn wild_card_contenders(
    teams: &HashMap<String, TeamInfo>,
    season_parameters: &SeasonParameters,
    standings: &HashMap<String, Record>,
    max_wins: &HashMap<String, u32>,
    remaining_matchups: &HashMap<(String, String), u32>,
    date: &String,
) -> (HashMap<String, ContentionStatus>, Vec<String>) {
    let mut standings_by_league: HashMap<String, Vec<(String, Record)>> = HashMap::new();
    for (team, record) in standings.iter() {
        let info = teams.get(team).unwrap();
        let league = info.league.clone();
        standings_by_league
            .entry(league)
            .or_default()
            .push((team.clone(), record.clone()));
    }
    let mut naive_contenders: HashMap<String, ContentionStatus> = HashMap::new();
    let mut teams_we_cant_catch: HashMap<String, Vec<String>> = HashMap::new();
    let mut teams_we_can_only_tie: HashMap<String, Vec<String>> = HashMap::new();
    let mut real_rivals: HashMap<String, HashSet<String>> = HashMap::new();
    let mut ignored_teams_by_division_by_team: HashMap<String, HashMap<String, Vec<String>>> =
        HashMap::new();
    let mut messages: Vec<String> = Vec::new();

    for (_league, standings) in standings_by_league.iter() {
        // standings.sort_by_key(|(_, record)| record.wins);
        for (i, (team, record)) in standings.iter().enumerate() {
            let teams_i_cant_catch = teams_we_cant_catch.entry(team.clone()).or_default();
            let teams_i_can_only_tie = teams_we_can_only_tie.entry(team.clone()).or_default();
            let my_max_wins = max_wins.get(team).unwrap();
            let my_wins = record.wins;
            let ignored_teams_by_division_entry =
                ignored_teams_by_division_by_team.entry(team.clone());
            let ignored_teams_by_division = ignored_teams_by_division_entry.or_default();
            if team == "PHI" {
                println!("debug: Philadelphia's my_max_wins: {}", my_max_wins); //
            }
            for (j, (other_team, other_record)) in standings.iter().enumerate() {
                if i == j {
                    continue;
                }
                if team == "PHI" {
                    println!(
                        "debug: Philadelphia's wild card rival {} has {} wins.",
                        other_team, other_record.wins
                    );
                }
                if other_record.wins > *my_max_wins {
                    let rival_division = teams[other_team].division.clone();
                    let ignored_so_far =
                        ignored_teams_by_division.entry(rival_division).or_default();
                    if ignored_so_far.len() < season_parameters.winners_per_division {
                        ignored_so_far.push(other_team.clone());
                    } else {
                        teams_i_cant_catch.push(other_team.clone());
                        if teams_i_cant_catch.len() >= season_parameters.wild_card_count {
                            break;
                        }
                    }
                } else if other_record.wins == *my_max_wins {
                    teams_i_can_only_tie.push(other_team.clone());
                    real_rivals
                        .entry(team.clone())
                        .or_default()
                        .insert(other_team.clone());
                    if !season_parameters.ties_ok {
                        // This is fully non-functional for 2020 and post-2021 seasons but then so is everything I do.
                        if teams_i_can_only_tie.len() + teams_i_cant_catch.len()
                            >= season_parameters.wild_card_count
                        {
                            break;
                        }
                    }
                } else if max_wins[other_team] >= my_wins {
                    real_rivals
                        .entry(team.clone())
                        .or_default()
                        .insert(other_team.clone());
                }
            }
            println!(
                "debug: {} is ignoring {:?}, cannot catch {:?}, and can only tie {:?}",
                team, ignored_teams_by_division, teams_i_cant_catch, teams_i_can_only_tie
            );
            if teams_i_cant_catch.len() + teams_i_can_only_tie.len()
                < season_parameters.wild_card_count
            {
                println!("debug: Therefore {team} is in contention.");
                naive_contenders.insert(team.clone(), ContentionStatus::InContention);
            } else if teams_i_cant_catch.len() < season_parameters.wild_card_count {
                if season_parameters.ties_ok {
                    println!("debug: Therefore {team} is in contention.");
                    naive_contenders.insert(team.clone(), ContentionStatus::InContention);
                } else {
                    naive_contenders.insert(team.clone(), ContentionStatus::Ambiguous);
                }
            }
        }
    }
    // let mut keys: Vec<_> = naive_contenders.keys().collect();
    // keys.sort();
    // for key in keys {
    //     println!("{} is naively {:?}", key, naive_contenders[key]);
    // }
    // So now we have the set of real rivals.
    let mut contenders: HashMap<String, ContentionStatus> = HashMap::new();

    for team in iter_sorted(naive_contenders.keys()) {
        // what information do we need to figure this out?
        // we could just brute force the entire league, no, can't do that, some teams can't win the division
        // we need to put teams_i_cant_catch into as many open slots as we can.
        //
        let mut next_open_division_slots = Vec::new();
        println!(
            "debug: ignored_teams_by_division_by_team[{}]: {:?}",
            team, ignored_teams_by_division_by_team[team]
        );
        let rival_divisions: HashSet<String> = match real_rivals.get(team) {
            Some(r) => r.iter().map(|t| teams[t].division.clone()).collect(),
            None => {
                println!(
                    "debug: {} is not in real_rivals, did they clinch already?",
                    team
                );
                HashSet::new()
            }
        };
        for division in rival_divisions {
            let ignored = match ignored_teams_by_division_by_team[team].get(&division) {
                Some(v) => v.len(),
                None => 0,
            };
            next_open_division_slots.push((
                division.clone(),
                season_parameters.winners_per_division - ignored,
            ));
        }
        let open_wild_card_slots =
            season_parameters.wild_card_count - teams_we_cant_catch[team].len();
        if !real_rivals.contains_key(team) {
            contenders.insert(team.clone(), ContentionStatus::InContention);
            continue;
        }
        let assumed_division_winners: HashSet<String> = ignored_teams_by_division_by_team[team]
            .iter()
            .fold(Vec::new(), |mut acc, (_, v)| {
                acc.extend(v.clone());
                acc
            })
            .into_iter()
            .collect();
        println!("debug: Going to recurse wild card scenarios for {} with assumed_division_winners {:?} next_open_division_slots {:?}, wild card slots conceded to {:?}, and open_wild_card_slots {:?}", team, assumed_division_winners, next_open_division_slots, teams_we_cant_catch, open_wild_card_slots);
        match recurse_wild_card_scenarios(
            teams,
            season_parameters,
            standings,
            max_wins,
            remaining_matchups,
            &next_open_division_slots,
            &open_wild_card_slots,
            &real_rivals[team],
            &assumed_division_winners,
            team,
        ) {
            MatchupsResult::Okay => {
                contenders.insert(team.clone(), ContentionStatus::InContention);
            }
            MatchupsResult::Bad(failures) => {
                messages.push(format!("{}", dedupe_and_format_failures(failures)));
                let display_name = teams.get(team).unwrap().display_name.clone();
                messages.push(format!("It looked like the {} were in wildcard contention after {} but the remaining intra-contender games ruled them out.", display_name, date));
            }
        }
    }
    (contenders, messages)
}

pub fn recurse_wild_card_scenarios(
    teams: &HashMap<String, TeamInfo>,
    season_parameters: &SeasonParameters,
    standings: &HashMap<String, Record>,
    max_wins: &HashMap<String, u32>,
    remaining_matchups: &HashMap<(String, String), u32>,
    open_division_slots: &Vec<(String, usize)>,
    wild_card_slots: &usize,
    rivals: &HashSet<String>,
    assumed_division_winners: &HashSet<String>,
    team: &String,
) -> MatchupsResult {
    let mut next_open_division_slots = open_division_slots.clone();
    if let Some((this_division, division_slots)) = next_open_division_slots.pop() {
        // for this division we consider every possibility of who might win
        let rivals_in_this_division: Vec<&String> = rivals
            .iter()
            .filter(|t| teams[*t].division == this_division)
            .collect();

        let division_winning_subsets = rivals_in_this_division
            .into_iter()
            .combinations(division_slots);
        let mut all_failures: Vec<(String, String)> = Vec::new();
        for subset in division_winning_subsets {
            let mut remaining_rivals = rivals.clone();
            let mut next_division_winners = assumed_division_winners.clone();
            for division_winner in subset.clone().iter() {
                remaining_rivals.remove(*division_winner);
                next_division_winners.insert((*division_winner).clone());
            }
            println!(
                "debug: Considering the situation for {} where the newly added {} division winners are {:?} so the total division winners are {:?} and the wild card remaining_rivals are {:?}...",
                team, this_division, subset, next_division_winners, remaining_rivals
            );
            match recurse_wild_card_scenarios(
                teams,
                season_parameters,
                standings,
                max_wins,
                remaining_matchups,
                &next_open_division_slots,
                wild_card_slots,
                &remaining_rivals,
                &next_division_winners,
                team,
            ) {
                MatchupsResult::Okay => return MatchupsResult::Okay,
                MatchupsResult::Bad(failures) => all_failures.extend(failures),
            }
        }
        // if there were a way to contend we would have returned Ok above and broken out. but we didn't. So let's
        // bubble up all the failures, still tagged with the assumptions that produced them.
        MatchupsResult::Bad(all_failures)
    } else {
        // no one in "rivals" is going to win a division now. But there might be more than one wild card slot.
        check_internal_matchups(
            remaining_matchups,
            standings,
            team,
            max_wins.get(team).unwrap(),
            &rivals.into_iter().cloned().collect(),
            wild_card_slots,
            &format!(
                "Assuming the division winners are {:?}, ",
                assumed_division_winners
            ), // not using label for now but I might later.
        )
    }
}

fn dedupe_and_format_failures(failures: Vec<(String, String)>) -> String {
    // The same underlying failure message can show up under multiple sets of assumed
    // division winners, so dedupe by message and note how many assumption sets hit it.
    let mut assumption_sets_by_message: HashMap<String, usize> = HashMap::new();
    for (_assumed_winners, message) in failures.into_iter() {
        *assumption_sets_by_message.entry(message).or_insert(0) += 1;
    }
    if assumption_sets_by_message.len() == 1 {
        let (only_message, _) = assumption_sets_by_message.iter().min().unwrap();
        only_message.clone()
    } else {
        let mut unique_messages: Vec<String> = assumption_sets_by_message
            .into_iter()
            .map(|(message, count)| {
                if count > 1 {
                    format!("Under {} different sets of assumptions, {}", count, message)
                } else {
                    format!("Under one specific set of assumptions, {}", message)
                }
            })
            .collect();
        unique_messages.sort();
        unique_messages.iter().join(" ")
    }
}

pub fn division_contenders(
    teams: &HashMap<String, TeamInfo>,
    season_parameters: &SeasonParameters,
    standings: &HashMap<String, Record>,
    max_wins: &HashMap<String, u32>,
    remaining_matchups: &HashMap<(String, String), u32>,
    date: &String,
) -> HashMap<String, ContentionStatus> {
    let mut standings_by_division: HashMap<String, Vec<(String, Record)>> = HashMap::new();
    for (team, record) in standings.iter() {
        let info = teams.get(team).unwrap();
        let division = info.division.clone();
        standings_by_division
            .entry(division)
            .or_default()
            .push((team.clone(), record.clone()));
    }
    let mut naive_contenders: HashMap<String, ContentionStatus> = HashMap::new();
    let mut real_rivals: HashMap<String, Vec<String>> = HashMap::new();
    let mut teams_we_cant_catch: HashMap<String, Vec<String>> = HashMap::new();
    let mut teams_we_can_only_tie: HashMap<String, Vec<String>> = HashMap::new();
    for (_division, division_standings) in standings_by_division.iter() {
        // standings.sort_by_key(|(_, record)| record.wins);
        // println!("Considering contenders in the {} division...", _division);
        for (i, (team, record)) in division_standings.iter().enumerate() {
            let teams_i_cant_catch = teams_we_cant_catch.entry(team.clone()).or_default();
            let teams_i_can_only_tie = teams_we_can_only_tie.entry(team.clone()).or_default();
            let my_max_wins = max_wins.get(team).unwrap();
            let my_wins = record.wins;
            /*
            if team == "MIL" {
                println!("Milwaukee's my_max_wins: {}", my_max_wins); //
            }
            */
            for (j, (other_team, other_record)) in division_standings.iter().enumerate() {
                if i == j {
                    continue;
                }
                // if team == "SFN" {
                //     println!(
                //         "San Francisco's division rival {} has {} wins.",
                //         other_team, other_record.wins
                //     );
                // }
                if other_record.wins > *my_max_wins {
                    teams_i_cant_catch.push(other_team.clone());
                    if teams_i_cant_catch.len() >= season_parameters.winners_per_division {
                        break;
                    }
                } else if other_record.wins == *my_max_wins {
                    teams_i_can_only_tie.push(other_team.clone());
                    real_rivals
                        .entry(team.clone())
                        .or_default()
                        .push(other_team.clone());
                    if !season_parameters.ties_ok {
                        if teams_i_can_only_tie.len() + teams_i_cant_catch.len()
                            >= season_parameters.winners_per_division
                        {
                            break;
                        }
                    }
                } else if max_wins[other_team] >= my_wins {
                    real_rivals
                        .entry(team.clone())
                        .or_default()
                        .push(other_team.clone());
                }
            }
            // if !teams_i_cant_catch.is_empty() {
            //     println!("teams {team} can't catch: {:?}", teams_i_cant_catch);
            // }
            if teams_i_cant_catch.len() + teams_i_can_only_tie.len()
                < season_parameters.winners_per_division
            {
                naive_contenders.insert(team.clone(), ContentionStatus::InContention);
            } else if teams_i_cant_catch.len() < season_parameters.winners_per_division {
                if season_parameters.ties_ok {
                    naive_contenders.insert(team.clone(), ContentionStatus::InContention);
                } else {
                    naive_contenders.insert(team.clone(), ContentionStatus::Ambiguous);
                }
            }
        }
    }
    // let mut keys: Vec<_> = naive_contenders.keys().collect();
    // keys.sort();
    // for key in keys {
    //     println!("{} is naively {:?}", key, naive_contenders[key]);
    // }
    let mut contenders: HashMap<String, ContentionStatus> = HashMap::new();

    for team in iter_sorted(naive_contenders.keys()) {
        if !real_rivals.contains_key(team) {
            contenders.insert(team.clone(), ContentionStatus::InContention);
            continue;
        }
        if teams_we_cant_catch[team].len() >= season_parameters.winners_per_division {
            panic!(
                "How is {} a contender at all if they can't catch any of {:?}",
                team, teams_we_cant_catch[team]
            );
        }
        let slots_remaining =
            season_parameters.winners_per_division - teams_we_cant_catch[team].len();
        println!(
            "debug: Calling check_internal_matchups for {} in the DIVISION race.",
            team
        );
        match check_internal_matchups(
            remaining_matchups,
            standings,
            team,
            &max_wins[team],
            &real_rivals[team],
            &slots_remaining,
            &String::new(),
        ) {
            MatchupsResult::Okay => {
                contenders.insert(team.clone(), ContentionStatus::InContention);
            }
            MatchupsResult::Bad(s) => {
                println!("{}", dedupe_and_format_failures(s));
                let display_name = teams.get(team).unwrap().display_name.clone();
                println!("It looked like the {} were in contention after {} but the remaining intra-division games ruled them out.", display_name, date);
            }
        }
    }
    contenders
}

#[derive(Debug, Clone)]
pub enum MatchupsResult {
    Okay,
    Bad(Vec<(String, String)>),
}

pub fn sum_of_wins(standings: &HashMap<String, Record>, rivals: &Vec<String>) -> u32 {
    rivals.iter().map(|t| standings[t].wins).sum()
}

pub fn check_internal_matchups(
    remaining_matchups: &HashMap<(String, String), u32>,
    standings: &HashMap<String, Record>,
    team: &String,
    max_wins: &u32,
    rivals: &Vec<String>,
    slots: &usize,
    label: &String,
) -> MatchupsResult {
    println!(
        "debug: checking internal matchups among {}'s rivals for the last {} division or wild card slot(s), {:?}",
        team, slots, rivals
    );
    if *slots > rivals.len() {
        return MatchupsResult::Okay;
    }
    let slots_to_concede = slots - 1;

    let subsets_to_ignore: Vec<HashSet<String>> = rivals
        .clone()
        .into_iter()
        .combinations(slots_to_concede)
        .map(|comb| comb.into_iter().collect())
        .collect();
    let mut all_failures: Vec<(String, String)> = Vec::new();

    for subset in subsets_to_ignore {
        let remaining_rivals: Vec<String> = rivals
            .clone()
            .into_iter()
            .filter(|t| !subset.contains(t))
            .collect();
        println!("debug: Considering the case where {} concedes wild card slots to {:?} and our remaining rivals are {:?}", team, subset, remaining_rivals);
        edmonds_karp_for_last_slot(
            remaining_matchups,
            standings,
            team,
            max_wins,
            &remaining_rivals,
            label,
        );
        let inner_result = check_internal_matchups_for_last_slot(
            remaining_matchups,
            standings,
            team,
            max_wins,
            &remaining_rivals,
            label,
        );
        match inner_result {
            MatchupsResult::Okay => return MatchupsResult::Okay,
            MatchupsResult::Bad(failures) => {
                println!(
                    "debug: Well that didn't work out for {} because {:?}. Maybe we can try another one.",
                    team, failures
                );
                all_failures.extend(failures.into_iter());
            }
        }
        println!(
            "debug: Seems like none of those worked out well for {}",
            team
        );
    }
    MatchupsResult::Bad(all_failures)
}

pub fn check_internal_matchups_for_last_slot(
    remaining_matchups: &HashMap<(String, String), u32>,
    standings: &HashMap<String, Record>,
    team: &String,
    max_wins: &u32,
    rivals: &Vec<String>,
    label: &String,
) -> MatchupsResult {
    println!(
        "debug: checking internal matchups among {}'s rivals for the last slot, {:?}",
        team, rivals
    );
    let mut allowable_wins: HashMap<String, u32> = HashMap::new();
    for rival in rivals {
        let rival_wins = standings.get(rival).unwrap().wins;
        if rival_wins > *max_wins {
            panic!(
                "{} has max_wins of {} but {} has {} wins. How did we get here?",
                team, max_wins, rival, rival_wins
            );
        }
        let value = *max_wins - rival_wins;
        allowable_wins.insert(rival.clone(), value);
    }

    let mut will_this_work: Vec<String> = rivals.clone();
    will_this_work.sort_by_key(|t| standings[t].wins);
    will_this_work.reverse();
    for subset_size in 2..=will_this_work.len() {
        let subsets: Vec<Vec<String>> = will_this_work
            .clone()
            .into_iter()
            .combinations(subset_size)
            .collect();
        let mut sorted_subsets = subsets.clone();
        sorted_subsets.sort_by(|s1, s2| {
            sum_of_wins(standings, s1)
                .cmp(&sum_of_wins(standings, s2))
                .then(s2.cmp(s1)) // decreasing by wins but ascending by alphabet
        });
        sorted_subsets.reverse();
        // println!(
        //     "debug: {}'s opponents are in sorted_subsets: {:?}",
        //     team, sorted_subsets
        // );
        for subset in sorted_subsets {
            let subset_clone_1 = subset.clone();
            let subset_allowable_wins = subset_clone_1
                .into_iter()
                .map(|rival| allowable_wins[&rival])
                .sum();
            let mut total_matchups = 0;
            let subset_clone_2 = subset.clone();
            for pair in subset_clone_2.into_iter().combinations(2) {
                let pair_matchups =
                    get_alphabetical(remaining_matchups, pair[0].clone(), pair[1].clone())
                        .unwrap_or(0);
                total_matchups += pair_matchups;
                // if team == "DET" {
                //     println!(
                //     "debug: While calculating subset {:?}, there are {} remaining matchups between {} and {}, so total_matchups is {}",
                //     subset, pair_matchups, pair[0], pair[1], total_matchups
                // );
                // }
            }
            if total_matchups > subset_allowable_wins {
                let mut printable_subset = subset.clone();
                printable_subset.sort();
                let message = str::replace(
                    &format!("{} can only allow {:?} to win {} total games but they have {} games left against each other.",  team, printable_subset, subset_allowable_wins, total_matchups),
                    "\"", 
                    "'");
                return MatchupsResult::Bad(vec![(label.clone(), message)]);
            }
        }
    }
    MatchupsResult::Okay
}

pub fn increment_alphabetical(
    hmap: &mut HashMap<(String, String), u32>,
    key1: String,
    key2: String,
) {
    let alpha_pair = if key1 < key2 {
        (key1.clone(), key2.clone())
    } else {
        (key2.clone(), key1.clone())
    };
    hmap.entry(alpha_pair)
        .and_modify(|count| *count += 1)
        .or_insert(1);
}

pub fn get_alphabetical(
    hmap: &HashMap<(String, String), u32>,
    key1: String,
    key2: String,
) -> Option<u32> {
    let alpha_pair = if key1 < key2 {
        (key1.clone(), key2.clone())
    } else {
        (key2.clone(), key1.clone())
    };
    hmap.get(&alpha_pair).copied()
}

pub fn remaining_matchups_after_date(
    played: &Vec<PlayedGame>,
    unplayed: &Vec<UnplayedGame>,
    date: &NaiveDate,
) -> HashMap<(String, String), u32> {
    let mut remaining_matchups: HashMap<(String, String), u32> = HashMap::new();
    for game in played {
        if game.completion_date > *date {
            increment_alphabetical(
                &mut remaining_matchups,
                game.home.clone(),
                game.visitor.clone(),
            );
        }
    }
    for game in unplayed {
        increment_alphabetical(
            &mut remaining_matchups,
            game.home.clone(),
            game.visitor.clone(),
        );
    }
    remaining_matchups
}

pub fn calculate_max_wins(
    standings: &HashMap<String, Record>,
    teams: &HashMap<String, TeamInfo>,
    season_lengths: &HashMap<String, u32>,
    use_winning_percentage: bool,
) -> HashMap<String, u32> {
    let max_wins: HashMap<String, u32> = if use_winning_percentage {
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
    max_wins
}

pub fn format_division_elimination(
    teams: &HashMap<String, TeamInfo>,
    season_lengths: &HashMap<String, u32>,
    tomorrows_standings: &HashMap<String, Record>,
    tomorrows_date_string: &String,
    team: &String,
) -> String {
    let team_info = teams.get(team).unwrap();
    let display_name = &team_info.display_name;
    let games_to_go = season_lengths.get(&team_info.league).unwrap()
        - tomorrows_standings.get(team).unwrap().wins
        - tomorrows_standings.get(team).unwrap().losses;
    let division = &team_info.division;
    format!("The {display_name} were eliminated from the {division} title on {tomorrows_date_string} with {games_to_go} games left to play.")
}

pub fn format_wild_card_elimination(
    teams: &HashMap<String, TeamInfo>,
    season_lengths: &HashMap<String, u32>,
    tomorrows_standings: &HashMap<String, Record>,
    tomorrows_date_string: &String,
    team: &String,
) -> String {
    let team_info = teams.get(team).unwrap();
    let display_name = &team_info.display_name;
    let games_to_go = season_lengths.get(&team_info.league).unwrap()
        - tomorrows_standings.get(team).unwrap().wins
        - tomorrows_standings.get(team).unwrap().losses;
    let league = &team_info.league;
    format!("The {display_name} were eliminated from {league} wildcard contention on {tomorrows_date_string} with {games_to_go} games left to play.")
}

fn iter_sorted<T: Ord>(iter: impl Iterator<Item = T>) -> impl Iterator<Item = T> {
    let mut sorted: Vec<T> = iter.collect();
    sorted.sort();
    sorted.into_iter()
}

pub fn parameters_for_year(year: &u32) -> SeasonParameters {
    if (*year >= 1995) && (*year <= 2011) {
        SeasonParameters {
            winners_per_division: 1,
            wild_card_count: 1,
            special_message: None,
            use_winning_percentage: false,
            ties_ok: true,
        }
    } else if ((*year >= 2012) && (*year <= 2019)) || *year == 2021 {
        SeasonParameters {
            winners_per_division: 1,
            wild_card_count: 2,
            special_message: None,
            use_winning_percentage: false,
            ties_ok: true,
        }
    } else {
        panic!("year {} is not supported", year);
    }
}
pub fn format_list(strings: &Vec<String>) -> String {
    match strings.len() {
        0 => String::new(),
        1 => strings[0].clone(),
        2 => strings.join(" and "),
        _ => {
            let (last_string, all_but_last) = strings.split_last().unwrap();
            let last_formatted = format!("and {}", last_string);
            let mut output_vec = all_but_last.to_vec();
            output_vec.push(last_formatted);
            output_vec.join(", ")
        }
    }
}
pub fn format_team_id_list(
    all_teams: &HashMap<String, TeamInfo>,
    team_ids: &Vec<String>,
) -> String {
    let team_names: Vec<String> = iter_sorted(team_ids.iter())
        .map(|t| format!("the {}", all_teams[t].display_name))
        .collect();
    format_list(&team_names)
}

pub fn run_one_year_retro(year: &u32) {
    let game_log =
        parse_game_log(&format!("../non_git_data/retrosheet_2026/gl{year}.txt")).unwrap();
    println!("debug: There are {} logged games.", game_log.len());
    let schedule_has_headers = !matches!(year, 1904 | 1921 | 1933);
    let schedule = parse_schedule(
        &format!("../non_git_data/retrosheet_2026/{year}schedule.csv"),
        schedule_has_headers,
    )
    .unwrap();
    let current_names =
        parse_current_names("../non_git_data/retrosheet_2026/CurrentNames.csv").unwrap();
    let teams = teams_for_year(&current_names, &year);
    let params = parameters_for_year(&year);
    if let Some(ref special_message) = params.special_message {
        println!("{}", special_message);
    }
    println!("This season has {} teams.", teams.len());
    println!(
        "The top {} teams from each division go to the postseason, plus {} wild cards.",
        params.winners_per_division, params.wild_card_count
    );
    let season_lengths = get_season_lengths(&schedule, &teams);

    for (league, games) in iter_sorted(season_lengths.iter()) {
        println!("The {league} has {games} games per team.");
    }
    let (played, unplayed) = retrosheet_to_played_unplayed(year, &game_log, &schedule);
    let max_date = played.iter().map(|g| g.completion_date).max().unwrap();
    let min_date = played.iter().map(|g| g.completion_date).min().unwrap();
    let mut current_date = max_date;
    let mut div_contenders: HashMap<String, ContentionStatus> = HashMap::new();
    let mut todays_wild_card_contenders: HashMap<String, ContentionStatus> = HashMap::new();
    let mut tomorrows_div_contenders: HashMap<String, ContentionStatus> = HashMap::new();
    let mut tomorrows_wild_card_contenders: HashMap<String, ContentionStatus> = HashMap::new();
    let mut tomorrows_standings: HashMap<String, Record> = HashMap::new();
    let mut tomorrows_date_string: String = String::new();

    while (current_date >= min_date)
        && ((div_contenders.len() < teams.len())
            || (todays_wild_card_contenders.len() < teams.len()))
    {
        let date_string = current_date.format("%Y%m%d").to_string();
        println!(
            "debug: Before we look at {}, there are {} division contenders and {} wild card contenders.",
            date_string,
            div_contenders.len(),
            todays_wild_card_contenders.len()
        );
        let standings = calculate_standings(&played, Some(current_date), Some(&teams));
        let max_wins: HashMap<String, u32> = calculate_max_wins(
            &standings,
            &teams,
            &season_lengths,
            params.use_winning_percentage,
        );
        let remaining_matchups = remaining_matchups_after_date(&played, &unplayed, &current_date);
        println!(
            "debug: remaining_matchups after {}: {:?}",
            date_string, remaining_matchups
        );
        let brute_force_values: Option<u32> = remaining_matchups
            .values()
            .try_fold(1, |acc: u32, x: &u32| acc.checked_mul(x + 1));
        match brute_force_values {
            Some(number) => println!(
                "debug: To brute force this we would have to consider {} scenarios.",
                number
            ),
            None => println!(
                "debug: To brute force this we would have to consider more than 2^32 scenarios.",
            ),
        };
        div_contenders = division_contenders(
            &teams,
            &params,
            &standings,
            &max_wins,
            &remaining_matchups,
            &date_string,
        );
        // println!(
        //     "There are {} div_contenders which may or may not be less than {} teams",
        //     div_contenders.len(),
        //     teams.len()
        // );
        let wild_card_messages: Vec<String>;
        (todays_wild_card_contenders, wild_card_messages) = wild_card_contenders(
            &teams,
            &params,
            &standings,
            &max_wins,
            &remaining_matchups,
            &date_string,
        );
        println!(
            "debug: wild_card_contenders: {:?}",
            todays_wild_card_contenders
        );
        if current_date == max_date {
            let mut winners_by_division: HashMap<String, Vec<String>> = HashMap::new();
            for team in div_contenders.keys() {
                winners_by_division
                    .entry(teams[team].division.clone())
                    .or_default()
                    .push(team.clone());
            }
            for (division, winners) in iter_sorted(winners_by_division.iter()) {
                if winners.len() > params.winners_per_division {
                    println!(
                        "The regular season ended with a tie in the {} between {}.",
                        division,
                        format_team_id_list(&teams, &winners)
                    );
                } else if winners.len() < params.winners_per_division {
                    panic!(
                        "Uh I expected {} winners in the {} but I got {:?}",
                        params.winners_per_division, division, winners
                    )
                }
            }

            let mut wild_cards_by_league: HashMap<String, Vec<String>> = HashMap::new();
            for team in todays_wild_card_contenders.keys() {
                if !div_contenders.contains_key(team) {
                    wild_cards_by_league
                        .entry(teams[team].league.clone())
                        .or_default()
                        .push(team.clone());
                }
            }
            println!("debug: wild_cards_by_league: {:?}", wild_cards_by_league);
            for (league, winners) in wild_cards_by_league {
                if winners.len() > params.wild_card_count {
                    println!(
                        "The regular season ended with a tie for the {} wild card between {}.",
                        league,
                        format_team_id_list(&teams, &winners)
                    )
                } else if winners.len() < params.wild_card_count {
                    panic!(
                        "Uh I expected {} wild cards in the {} but I got {:?}",
                        params.wild_card_count, league, winners
                    )
                }
            }
        } else {
            if tomorrows_div_contenders.is_empty() {
                panic!("tomorrows_div_contenders is empty");
            }
            if tomorrows_wild_card_contenders.is_empty() {
                panic!("tomorrows_div_contenders is empty");
            }
            if tomorrows_standings.is_empty() {
                panic!("tomorrows_standings is empty");
            }
            let mut eliminated_teams: Vec<String> = Vec::new();
            for (team, _status) in div_contenders.iter() {
                if !tomorrows_div_contenders.contains_key(team) {
                    eliminated_teams.push(team.clone());
                }
            }
            for team in iter_sorted(eliminated_teams.iter()) {
                println!(
                    "{}",
                    format_division_elimination(
                        &teams,
                        &season_lengths,
                        &tomorrows_standings,
                        &tomorrows_date_string,
                        &team
                    )
                );
            }
            for message in wild_card_messages {
                println!("{}", message);
            }
            println!("debug: Are Cleveland contending for the wild card tomorrow? {:?} Are they contending today? {:?}", tomorrows_wild_card_contenders, todays_wild_card_contenders);
            for (team, _status) in tomorrows_wild_card_contenders.iter() {
                if !todays_wild_card_contenders.contains_key(team) {
                    panic!("{team} will be in contention tomorrow but they aren't today. This is a bug.")
                }
            }
            eliminated_teams = Vec::new();
            for (team, _status) in todays_wild_card_contenders.iter() {
                if !tomorrows_wild_card_contenders.contains_key(team) {
                    eliminated_teams.push(team.clone());
                }
            }
            for team in iter_sorted(eliminated_teams.iter()) {
                println!(
                    "{}",
                    format_wild_card_elimination(
                        &teams,
                        &season_lengths,
                        &tomorrows_standings,
                        &tomorrows_date_string,
                        &team
                    )
                );
            }
        }
        // panic!("I only care about the first day of the season.");
        current_date = current_date.pred_opt().unwrap();
        tomorrows_div_contenders = div_contenders.clone();
        tomorrows_wild_card_contenders = todays_wild_card_contenders.clone();
        tomorrows_standings = standings.clone();
        tomorrows_date_string = date_string;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_retrosheet_date_parses_yyyymmdd() {
        let date = parse_retrosheet_date("19990701").unwrap();
        assert_eq!(date, NaiveDate::from_ymd_opt(1999, 7, 1).unwrap());
    }

    #[test]
    fn parse_retrosheet_date_rejects_garbage() {
        assert!(parse_retrosheet_date("not-a-date").is_err());
    }

    #[test]
    fn alphabetical_matchups_are_order_independent() {
        let mut matchups: HashMap<(String, String), u32> = HashMap::new();
        increment_alphabetical(&mut matchups, "NYA".to_string(), "BOS".to_string());
        increment_alphabetical(&mut matchups, "BOS".to_string(), "NYA".to_string());
        assert_eq!(
            get_alphabetical(&matchups, "NYA".to_string(), "BOS".to_string()),
            Some(2)
        );
        assert_eq!(
            get_alphabetical(&matchups, "BOS".to_string(), "NYA".to_string()),
            Some(2)
        );
        assert_eq!(
            get_alphabetical(&matchups, "SEA".to_string(), "HOU".to_string()),
            None
        );
    }

    #[test]
    fn sum_of_wins_adds_up_rivals_records() {
        let mut standings: HashMap<String, Record> = HashMap::new();
        standings.insert(
            "HOU".to_string(),
            Record {
                wins: 90,
                losses: 60,
            },
        );
        standings.insert(
            "SEA".to_string(),
            Record {
                wins: 85,
                losses: 65,
            },
        );
        let rivals = vec!["HOU".to_string(), "SEA".to_string()];
        assert_eq!(sum_of_wins(&standings, &rivals), 175);
    }

    #[test]
    fn format_list_handles_zero_one_two_and_many() {
        assert_eq!(format_list(&vec![]), "");
        assert_eq!(format_list(&vec!["A".to_string()]), "A");
        assert_eq!(
            format_list(&vec!["A".to_string(), "B".to_string()]),
            "A and B"
        );
        assert_eq!(
            format_list(&vec!["A".to_string(), "B".to_string(), "C".to_string()]),
            "A, B, and C"
        );
    }

    #[test]
    fn dedupe_and_format_failures_leaves_a_single_message_alone() {
        let failures = vec![(
            "ARI".to_string(),
            "HOU can only allow X to win 18 games.".to_string(),
        )];
        assert_eq!(
            dedupe_and_format_failures(failures),
            "HOU can only allow X to win 18 games."
        );
    }

    #[test]
    fn dedupe_and_format_failures_ignores_repeats_when_only_one_distinct_message() {
        // A single distinct message is returned as-is, even if it showed up under
        // multiple assumption sets: dedupe_and_format_failures only starts labeling
        // messages with their assumption-set counts once there's more than one to
        // tell apart.
        let failures = vec![
            (
                "ARI".to_string(),
                "HOU can only allow X to win 18 games.".to_string(),
            ),
            (
                "SFN".to_string(),
                "HOU can only allow X to win 18 games.".to_string(),
            ),
        ];
        assert_eq!(
            dedupe_and_format_failures(failures),
            "HOU can only allow X to win 18 games."
        );
    }

    #[test]
    fn dedupe_and_format_failures_labels_each_distinct_message_with_its_count() {
        let assumptions_a = "ARI".to_string();
        let assumptions_b = "SFN".to_string();
        let assumptions_c = "LAN".to_string();
        let failures = vec![
            (
                assumptions_a,
                "HOU can only allow X to win 18 games.".to_string(),
            ),
            (
                assumptions_b,
                "HOU can only allow X to win 18 games.".to_string(),
            ),
            (
                assumptions_c,
                "SEA can only allow Y to win 20 games.".to_string(),
            ),
        ];
        assert_eq!(
            dedupe_and_format_failures(failures),
            "Under 2 different sets of division-winner assumptions, HOU can only allow X to win 18 games. Under one specific set of division-winner assumptions, SEA can only allow Y to win 20 games."
        );
    }

    // A clanker wrote the next two. I (mark, a human) have no idea what they do.
    #[test]
    fn check_internal_matchups_okay_when_rivals_have_room() {
        let mut standings: HashMap<String, Record> = HashMap::new();
        standings.insert(
            "SEA".to_string(),
            Record {
                wins: 80,
                losses: 70,
            },
        );
        standings.insert(
            "HOU".to_string(),
            Record {
                wins: 80,
                losses: 70,
            },
        );
        let mut remaining_matchups: HashMap<(String, String), u32> = HashMap::new();
        increment_alphabetical(
            &mut remaining_matchups,
            "SEA".to_string(),
            "HOU".to_string(),
        );
        let rivals = vec!["SEA".to_string(), "HOU".to_string()];
        let result = check_internal_matchups(
            &remaining_matchups,
            &standings,
            &"OAK".to_string(),
            &82,
            &rivals,
            &1,
            &String::new(),
        );
        assert!(matches!(result, MatchupsResult::Okay));
    }

    #[test]
    fn check_internal_matchups_bad_when_rivals_must_beat_each_other() {
        let mut standings: HashMap<String, Record> = HashMap::new();
        standings.insert(
            "SEA".to_string(),
            Record {
                wins: 81,
                losses: 70,
            },
        );
        standings.insert(
            "HOU".to_string(),
            Record {
                wins: 81,
                losses: 70,
            },
        );
        let mut remaining_matchups: HashMap<(String, String), u32> = HashMap::new();
        // SEA and HOU play each other 3 more times but can each only afford to win 1 more game,
        // so together they can't help but exceed the cap of 2 (only one slot is open).
        for _ in 0..3 {
            increment_alphabetical(
                &mut remaining_matchups,
                "SEA".to_string(),
                "HOU".to_string(),
            );
        }
        let rivals = vec!["SEA".to_string(), "HOU".to_string()];
        let result = check_internal_matchups(
            &remaining_matchups,
            &standings,
            &"OAK".to_string(),
            &82,
            &rivals,
            &1,
            &String::new(),
        );
        assert!(matches!(result, MatchupsResult::Bad(_)));
    }

    #[test]
    fn calculate_max_wins_subtracts_losses_from_season_length() {
        let mut standings: HashMap<String, Record> = HashMap::new();
        standings.insert(
            "HOU".to_string(),
            Record {
                wins: 90,
                losses: 60,
            },
        );
        let mut teams: HashMap<String, TeamInfo> = HashMap::new();
        teams.insert(
            "HOU".to_string(),
            TeamInfo {
                display_name: "Astros".to_string(),
                league: "AL".to_string(),
                division: "AL West".to_string(),
            },
        );
        let mut season_lengths: HashMap<String, u32> = HashMap::new();
        season_lengths.insert("AL".to_string(), 162);
        let max_wins = calculate_max_wins(&standings, &teams, &season_lengths, false);
        assert_eq!(max_wins["HOU"], 102);
    }
}
