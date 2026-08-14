use crate::get_alphabetical;
use crate::Record;
use pathfinding::directed::edmonds_karp::edmonds_karp_dense;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, Eq, Hash, PartialEq)]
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
    let mut vertices = vec![FlowNode::Source, FlowNode::Sink];
    let mut capacities: Vec<((FlowNode, FlowNode), i32)> = vec![];
    for rival in rivals {
        vertices.push(FlowNode::Team(rival));
        capacities.push((
            (FlowNode::Team(rival), FlowNode::Sink),
            allowable_wins[rival],
        ));
    }
    let mut k = 0;
    let mut total_wins_to_distribute = 0;
    for i in 0..rivals.len() {
        for j in (i + 1..rivals.len()) {
            let pair_label: &str = &pair_labels[k];
            k += 1;
            let pair_node = FlowNode::Pair((&rivals[i], &rivals[j]));
            vertices.push(pair_node);
            let pair_matchups =
                get_alphabetical(remaining_matchups, rivals[i].clone(), rivals[j].clone())
                    .unwrap_or(0);
            capacities.push((
                (FlowNode::Source, pair_node),
                pair_matchups.try_into().unwrap(),
            ));
            total_wins_to_distribute += pair_matchups;
            capacities.push(((pair_node, FlowNode::Team(&rivals[i])), i32::MAX));
            capacities.push(((pair_node, FlowNode::Team(&rivals[j])), i32::MAX));
        }
    }
    println!("debug: capacities is {:?}", capacities);
    // Compute maximum flow - returns a tuple of 3 elements: (flows, max_flow, min_cut)
    let (flows, max_flow, min_cut) =
        edmonds_karp_dense(&vertices, &FlowNode::Source, &FlowNode::Sink, capacities);

    println!(
        "debug: Maximum flow (which team would prefer to be >= {}): {}",
        total_wins_to_distribute, max_flow
    );
    // println!("debug: Edge assignments: {:?}", flows);
    println!("debug: Minimum cut edges: {:?}", min_cut);
    let mut relevant_teams = vec![];
    for ((n1, n2), _) in min_cut {
        if n2 == FlowNode::Sink {
            if let FlowNode::Team(t) = n1 {
                relevant_teams.push(t);
            } else {
                panic!("How did we get an edge from {:?} to Sink?", n1)
            }
        }
    }
    if max_flow < total_wins_to_distribute.try_into().unwrap() {
        println!(
            "debug: It seems like the teams blocking us might be {:?}",
            relevant_teams
        );
    }
}
