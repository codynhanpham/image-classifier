use std::path::PathBuf;
use std::collections::HashMap;

use anyhow::Ok;
use fastembed::{ImageEmbedding, ImageInitOptions, ImageEmbeddingModel};
use hora::core::ann_index::ANNIndex;

use crate::session::embedding::Embedding;


impl Embedding {
    /// For each query, calculate this Euclidean distance to top K nearest neighbors in the embedded model, then return the majority label
    pub fn classify(&self, query: &Vec<Vec<f32>>, k: Option<usize>) -> Result<Vec<String>, anyhow::Error> {
        let k = if let Some(k) = k {
            k
        } else {
            9
        };

        let dimension = self.dimension();
        let n = self.len();

        // Create the search index
        let mut index = hora::index::hnsw_idx::HNSWIndex::<f32, usize>::new(
            dimension,
            &hora::index::hnsw_params::HNSWParams::<f32>::default(),
        );
        for (i, sample) in self.embeddings.iter().enumerate().take(n) {
            index.add(sample, i).unwrap();
        }
        index.build(hora::core::metrics::Metric::Euclidean).unwrap();
        
        // Search for the nearest neighbors
        let mut results: Vec<String> = Vec::new();

        for query in query {
            let neighbors = index.search_nodes(&query, k);
            let mut counts: HashMap<String, f32> = HashMap::new();
            for neighbor in neighbors {
                let label = self.labels[neighbor.0.idx().unwrap()].clone();
                *counts.entry(label).or_insert(0f32) += 1f32 * (-1f32 * neighbor.1.log10()); // -log will be +Inf if distance is 0
            }
            let mut max_count: f32 = 0f32;
            let mut max_label = String::new();
            for (label, count) in counts.iter() {
                if *count > max_count {
                    max_count = *count;
                    max_label = label.clone();
                }
            }
            results.push(max_label);
        }

        Ok(results)
    }
}


pub fn run_inference(model_path: PathBuf, query_path: Vec<&PathBuf>) -> Result<(), anyhow::Error> {
    let model = ImageEmbedding::try_new(
        ImageInitOptions::new(ImageEmbeddingModel::UnicomVitB32).with_show_download_progress(true),
    )?;

    let embedding = Embedding::import(&model_path)?;
    let query = model.embed(query_path, Some(256))?;
    let results = embedding.classify(&query, None)?;

    println!("{:?}", results);

    Ok(())
}