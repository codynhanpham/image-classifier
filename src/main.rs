use clap::Parser;
use std::path::PathBuf;
mod io;
mod session;


#[derive(Parser, Debug)]
#[command(
    version,
    author,
    about,
    long_about="Create an image embedding model for image classification, or run inference using an existing embedding model",
    arg_required_else_help = true
)]
struct Args {
    /// Path to the root directory of the dataset (mutually exclusive with --model)
    #[arg(short, long, conflicts_with = "model")]
    dataset: Option<PathBuf>,

    /// Path to the model file (mutually exclusive with --dataset)
    #[arg(short, long, conflicts_with = "dataset", requires = "query")]
    model: Option<PathBuf>,

    /// Path to the query images, must be provided along with --model
    #[arg(short, long, requires = "model", num_args = 1..)]
    query: Option<Vec<PathBuf>>,
}

#[derive(Debug, Clone, Copy)]
enum SessionType {
    Inference,
    Embedding,
}


fn main() -> Result<(), anyhow::Error> {
    let args = Args::parse();
    let session_type: SessionType;

    if args.dataset.is_some() {
        session_type = SessionType::Embedding;
    }
    else if args.model.is_some() && args.query.is_some() {
        session_type = SessionType::Inference;
    }
    else {
        anyhow::bail!("Either [--dataset] or [--model && --query] must be provided");
    }

    match session_type {
        SessionType::Inference => session::inference::run_inference(args.model.unwrap(), args.query.unwrap().iter().collect())?,
        SessionType::Embedding => session::embedding::run_embedding(args.dataset.unwrap())?,
    }

    Ok(())
}