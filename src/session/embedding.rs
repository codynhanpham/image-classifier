use std::path::PathBuf;
use std::collections::HashMap;

use fastembed::{ImageEmbedding, ImageInitOptions, ImageEmbeddingModel};

use crate::io;

#[derive(Debug, Clone)]
pub struct Embedding {
    pub labels: Vec<String>,
    pub embeddings: Vec<Vec<f32>>,
}

impl Embedding {
    pub fn new(labels: Vec<&String>, embeddings: &Vec<Vec<f32>>) -> Self {
        assert!(labels.len() == embeddings.len());
        Self {
            labels: labels.iter().map(|s| s.to_string()).collect(),
            embeddings: embeddings.clone(),
        }
    }
    pub fn dimension(&self) -> usize {
        self.embeddings[0].len()
    }
    pub fn len(&self) -> usize {
        self.embeddings.len()
    }
    pub fn unique_labels(&self) -> Vec<String> {
        let mut unique_labels = self.labels.clone();
        unique_labels.sort();
        unique_labels.dedup();
        unique_labels
    }
    pub fn export(&self, path: &PathBuf) -> Result<(), anyhow::Error> {
        let mut file = std::fs::File::create(path)?;

        // Model is just a Embedding->HashMap with labels and embeddings as keys
        let mut model = HashMap::new();
        for (label, embedding) in self.labels.iter().zip(self.embeddings.iter()) {
            model.insert(label.clone(), embedding.clone());
        }
        let config = bincode::config::standard();
        bincode::encode_into_std_write(&model, &mut file, config)?;
        Ok(())
    }
    pub fn import(path: &PathBuf) -> Result<Self, anyhow::Error> {
        let mut file = std::fs::File::open(path)?;
        let config = bincode::config::standard();
        let model: HashMap<String, Vec<f32>> = bincode::decode_from_std_read(&mut file, config)?;
        let mut labels = Vec::new();
        let mut embeddings = Vec::new();
        for (label, embedding) in model.iter() {
            labels.push(label);
            embeddings.push(embedding.clone());
        }
        Ok(Self::new(labels, &embeddings))
    }
}



pub fn run_embedding(dataset_dir: PathBuf) -> Result<(), anyhow::Error> {
    let dataset = io::import::DataSet::new(&dataset_dir)?;
    
    let mut msg = String::new();
    msg.push_str("Train:");
    for (category, images) in dataset.train.iter() {
        msg.push_str(&format!(" [{category}: {} images]", images.len()));
    }
    msg.push_str("\nTest:");
    for (category, images) in dataset.test.iter() {
        msg.push_str(&format!(" [{category}: {} images]", images.len()));
    }
    println!("{}", msg);
    drop(msg);

    let (train_images, train_categories) = dataset.train_flatten();
    let (test_images, test_categories) = dataset.test_flatten();

    let model = ImageEmbedding::try_new(
        ImageInitOptions::new(ImageEmbeddingModel::UnicomVitB32).with_show_download_progress(true),
    )?;

    let model_outpath = dataset_dir.join("embeddings.bin");

    if model_outpath.exists() {
        print!("Model file already exists. Overwrite? (y/N): ");    
        let _ = std::io::Write::flush(&mut std::io::stdout());
        let mut input = String::new();
        std::io::stdin().read_line(&mut input)?;
        if input.trim().to_lowercase() != "y" {
            println!("Aborting...");
            return Ok(());
        }
    }

    println!("Generate embeddings from the train set. This will take a little while...");

    let train_query = model.embed(train_images, Some(256))?;

    let embedding = Embedding::new(train_categories, &train_query);
    embedding.export(&dataset_dir.join("embeddings.bin"))?;
    println!("Embeddings exported to: {}", model_outpath.display());

    println!("Running validation on the embedded model...");
    let validation_query = model.embed(test_images, Some(256))?;
    let validation_results = embedding.classify(&validation_query, None)?; // should be same length as test_categories
    
    // Calculate accuracy as percent error for each category
    let mut accuracy_table: HashMap<String, usize> = HashMap::new();
    for (i, category) in test_categories.iter().enumerate() {
        let actual = validation_results[i].clone();
        let expected = category.to_string();
        if !accuracy_table.contains_key(&category.to_string()) {
            accuracy_table.insert(category.to_string(), 0);
        }
        if actual == expected {
            accuracy_table.insert(category.to_string(), accuracy_table[&category.to_string()] + 1);
        }
    }

    println!("Validation accuracy per category:");
    for (category, images) in dataset.test.iter() {
        println!("{}: {:.2}%", category, 100f64 * accuracy_table[&category.to_string()] as f64 / images.len() as f64);
    }

    Ok(())
}