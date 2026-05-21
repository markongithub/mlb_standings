use clap::Parser;
use mlb_standings::run_one_year_retro;

#[derive(Parser)]
#[command(about = "Run standings for a Retrosheet season year.")]
struct Args {
    /// Season year (e.g. 1999)
    #[arg(long, short = 'y')]
    year: u32,
}

fn main() {
    let args = Args::parse();
    run_one_year_retro(&args.year);
}
