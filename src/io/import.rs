use std::fs;
use std::path::{Path, PathBuf};
use std::collections::{HashSet, HashMap};


#[derive(Debug, Clone, PartialEq, Eq)]
/// Data set folder is a folder containing:
/// - `train/` or `samples/` folder, which contains categorized image subfolders
///     + `train/category1/**/*.png(jpg/...)`
///     + `train/category2/**/*.png(jpg/...)`
///     + ...
/// - `test/` or `validation/ folder, which contains categorized image subfolders. The categories should be the same as the ones in the `train/` folder, while images should be different from the training set.
///     + `test/category1/**/*.png(jpg/...)`
///     + `test/category2/**/*.png(jpg/...)`
///     + ...
pub struct DataSet {
    pub train_root: PathBuf,
    pub test_root: PathBuf,
    pub categories: HashSet<String>,
    pub train: HashMap<String, Vec<PathBuf>>,
    pub test: HashMap<String, Vec<PathBuf>>,
}

impl DataSet {
    /// Create a new DataSet from a root directory
    pub fn new(rootdir: &Path) -> Result<Self, anyhow::Error> {
        validate_data_set(rootdir)
    }

    /// Get the number of images in the training set
    pub fn _ntrain(&self) -> usize {
        self.train.values().map(|v| v.len()).sum()
    }

    /// Get the number of images in the test set
    pub fn _ntest(&self) -> usize {
        self.test.values().map(|v| v.len()).sum()
    }

    /// Get the number of categories in the dataset
    pub fn _ncategories(&self) -> usize {
        self.categories.len()
    }


    // Flatten the train dataset into a single vec across all categories, along with a mapped category vec of the same length
    pub fn train_flatten(&self) -> (Vec<&PathBuf>, Vec<&String>) {
        let mut images = Vec::new();
        let mut categories = Vec::new();
        for (category, paths) in self.train.iter() {
            images.extend(paths.iter());
            categories.extend(std::iter::repeat(category).take(paths.len()));
        }
        (images, categories)
    }

    /// Flatten the test dataset into a single vec across all categories, along with a mapped category vec of the same length
    pub fn test_flatten(&self) -> (Vec<&PathBuf>, Vec<&String>) {
        let mut images = Vec::new();
        let mut categories = Vec::new();
        for (category, paths) in self.test.iter() {
            images.extend(paths.iter());
            categories.extend(std::iter::repeat(category).take(paths.len()));
        }
        (images, categories)
    }
}

fn validate_data_set(rootdir: &Path) -> Result<DataSet, anyhow::Error> {
    let train_aliases = ["train", "samples"];
    let test_aliases = ["test", "validation"];
    let allowed_extensions = ["png", "jpg", "jpeg", "tif", "tiff"];

    let train_root = find_folder_with_aliases(rootdir, &train_aliases)?
        .ok_or_else(|| anyhow::anyhow!("No train folder found (looked for: {:?})", train_aliases))?;

    let test_root = find_folder_with_aliases(rootdir, &test_aliases)?
        .ok_or_else(|| anyhow::anyhow!("No test folder found (looked for: {:?})", test_aliases))?;


    // Get categories from train folder with length validation
    let train_categories = get_categories(&train_root)?;
    if train_categories.len() < 2 {
        return Err(anyhow::anyhow!("Train folder must contain at least 2 category subfolders, found {}", train_categories.len()));
    }

    let test_categories = get_categories(&test_root)?;
    // Into HashSets for overlap validation
    let train_set: HashSet<_> = train_categories.iter().cloned().collect();
    let test_set: HashSet<_> = test_categories.iter().cloned().collect();
    
    if !train_set.is_subset(&test_set) {
        let missing: Vec<_> = train_set.difference(&test_set).collect();
        return Err(anyhow::anyhow!("Test folder is missing categories found in train: {:?}", missing));
    }


    // Recursively collect all image files in train and test folders

    let mut train_images = HashMap::new();
    for category in &train_categories {
        let category_path = train_root.join(category);
        let images = collect_images(&category_path, &allowed_extensions)?;
        if images.is_empty() {
            return Err(anyhow::anyhow!("Train category '{}' contains no images", category));
        }
        train_images.insert(category.clone(), images);
    }

    let mut test_images = HashMap::new();
    for category in &train_categories { // Only iterate over train categories to ensure they match
        let category_path = test_root.join(category);
        let images = collect_images(&category_path, &allowed_extensions)?;
        if images.is_empty() {
            return Err(anyhow::anyhow!("Test category '{}' contains no images", category));
        }
        test_images.insert(category.clone(), images);
    }

    Ok(DataSet {
        train_root,
        test_root,
        categories: train_set,
        train: train_images,
        test: test_images,
    })
}

fn find_folder_with_aliases(rootdir: &Path, aliases: &[&str]) -> Result<Option<PathBuf>, anyhow::Error> {
    for alias in aliases {
        let candidate = rootdir.join(alias);
        if candidate.exists() && candidate.is_dir() {
            return Ok(Some(candidate));
        }
    }
    Ok(None)
}

fn get_categories(dir: &Path) -> Result<Vec<String>, anyhow::Error> {
    let mut categories = Vec::new();
    
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        
        if path.is_dir() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                categories.push(name.to_string());
            }
        }
    }
    
    categories.sort();
    Ok(categories)
}

fn collect_images(dir: &Path, allowed_extensions: &[&str]) -> Result<Vec<PathBuf>, anyhow::Error> {
    let mut images = Vec::new();
    collect_images_recursive(dir, allowed_extensions, &mut images)?;
    Ok(images)
}

fn collect_images_recursive(dir: &Path, allowed_extensions: &[&str], images: &mut Vec<PathBuf>) -> Result<(), anyhow::Error> {
    if !dir.exists() {
        return Ok(());
    }

    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        
        if path.is_dir() {
            collect_images_recursive(&path, allowed_extensions, images)?;
        } else if path.is_file() {
            if let Some(extension) = path.extension().and_then(|ext| ext.to_str()) {
                if allowed_extensions.contains(&extension.to_lowercase().as_str()) {
                    images.push(path);
                }
            }
        }
    }
    
    Ok(())
}