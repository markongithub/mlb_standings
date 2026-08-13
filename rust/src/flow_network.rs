use crate::get_alphabetical;
use crate::Record;
use pathfinding::directed::edmonds_karp::edmonds_karp_dense;
use std::collections::HashMap;

pub enum FlowNode<'a> {
    Source,
    Sink,
    Team(&'a str),
    Pair((&'a str, &'a str)),
}

pub fn edmonds_karp_for_last_slot(
    remaining_matchups: &HashMap<(String, String), u32>,
    standings: &HashMap<String, Record>,
    team: &String,
    max_wins: &u32,
    rivals: &Vec<String>,
    label: &String,
) -> () {
    println!(
        "debug: Edmonds-Karping internal matchups among {}'s rivals for the last slot, {:?}",
        team, rivals
    );
    let mut allowable_wins: HashMap<String, i32> = HashMap::new();
    let mut total_allowable_wins = 0;
    for rival in rivals {
        let rival_wins = standings.get(rival).unwrap().wins;
        if rival_wins > *max_wins {
            panic!(
                "{} has max_wins of {} but {} has {} wins. How did we get here?",
                team, max_wins, rival, rival_wins
            );
        }
        let value = *max_wins - rival_wins;
        allowable_wins.insert(rival.clone(), value as i32);
        total_allowable_wins += value;
    }

    let mut pair_labels: Vec<String> = vec![];
    for i in 0..rivals.len() {
        for j in (i + 1)..rivals.len() {
            pair_labels.push(format!("{}-{}", rivals[i], rivals[j]));
        }
    }
    let mut vertices = vec!["source", "sink"];
    let mut capacities: Vec<((&str, &str), i32)> = vec![];
    for rival in rivals {
        vertices.push(rival);
        capacities.push(((rival, "sink"), allowable_wins[rival]));
    }
    let mut k = 0;
    let mut total_wins_to_distribute = 0;
    for i in 0..rivals.len() {
        for j in (i + 1..rivals.len()) {
            let pair_label: &str = &pair_labels[k];
            k += 1;
            vertices.push(pair_label);
            let pair_matchups =
                get_alphabetical(remaining_matchups, rivals[i].clone(), rivals[j].clone())
                    .unwrap_or(0);
            capacities.push((("source", &pair_label), pair_matchups.try_into().unwrap()));
            total_wins_to_distribute += pair_matchups;
            capacities.push(((&pair_label, &rivals[i]), i32::MAX));
            capacities.push(((&pair_label, &rivals[j]), i32::MAX));
        }
    }
    // Compute maximum flow - returns a tuple of 3 elements: (flows, max_flow, min_cut)
    let (flows, max_flow, min_cut) = edmonds_karp_dense(&vertices, &"source", &"sink", capacities);

    println!(
        "debug: Maximum flow (which team would prefer to be >= {}): {}",
        total_wins_to_distribute, max_flow
    );
    // println!("debug: Edge assignments: {:?}", flows);
    println!("debug: Minimum cut edges: {:?}", min_cut);
}
