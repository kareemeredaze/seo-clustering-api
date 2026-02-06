"""
SEO Keyword Clusterer - adapted for FastAPI background processing.
Based on the original seo-kmeans-clustering.py script.
"""

import os
import re
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from kneed import KneeLocator
import umap
import plotly.express as px

from app.services.task_manager import JobState, CancelledException

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"Keyword"}
OPTIONAL_METRIC_COLUMNS = {"Search Volume", "Keyword Diff CPC", "Position", "Traffic"}

STOPWORDS_FR = {
    "le", "la", "les", "un", "une", "des", "de", "du", "et", "ou",
    "mais", "pour", "par", "sur", "avec", "sans", "dans", "en",
    "au", "aux", "ce", "ces", "mon", "ton", "son", "ma", "ta", "sa",
    "mes", "tes", "ses", "notre", "votre", "leur", "nos", "vos", "leurs",
    "à", "a", "où", "y", "qui", "que", "quoi", "dont", "quel", "quelle",
    "quels", "quelles", "comment", "combien", "pourquoi", "quand",
    "plus", "moins", "très", "trop", "peu", "beaucoup", "assez",
    "si", "oui", "non", "ne", "ni", "pas", "jamais", "toujours",
    "est", "sont", "être", "avoir", "faire", "dire", "aller", "venir",
}


class SEOKeywordClusterer:
    def __init__(self, excel_path: str, output_dir: str, ml_models, job_state: JobState, n_clusters=None):
        self.excel_path = excel_path
        self.output_dir = output_dir
        self.model = ml_models.sentence_model
        self.nlp = ml_models.spacy_nlp
        self.job_state = job_state
        self.n_clusters = n_clusters

        self.df = None
        self.df_clean = None
        self.embeddings = None
        self.umap_embeddings = None
        self.clusters = None
        self.cluster_analysis = None
        self.optimal_k = None

    def _update_progress(self, step: str, pct: int):
        self.job_state.current_step = step
        self.job_state.progress_pct = pct
        self.job_state.steps_completed.append(step)
        logger.info(f"[{self.job_state.job_id}] {step} ({pct}%)")

    def _check_cancelled(self):
        if self.job_state.cancel_requested:
            raise CancelledException("Job cancelled by user")

    @staticmethod
    def clean_keyword(text):
        if pd.isna(text):
            return ""
        text = str(text).lower().strip()
        text = re.sub(r"https?://\S+", "", text)
        text = re.sub(r"[^a-zàâäéèêëïîôùûüÿçœæ\s-]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def load_data(self):
        self._update_progress("Chargement des donnees", 5)
        self.df = pd.read_excel(self.excel_path)

        missing = REQUIRED_COLUMNS - set(self.df.columns)
        if missing:
            raise ValueError(
                f"Colonnes requises manquantes: {missing}. "
                f"Colonnes trouvees: {list(self.df.columns)}"
            )

        missing_optional = OPTIONAL_METRIC_COLUMNS - set(self.df.columns)
        if missing_optional:
            logger.warning(f"Colonnes optionnelles absentes: {missing_optional}")

        self._update_progress(f"{len(self.df):,} mots-cles charges", 10)

    def preprocess_keywords(self):
        self._update_progress("Preprocessing des mots-cles", 12)
        self.df_clean = self.df.copy()
        self.df_clean["keyword_clean"] = self.df_clean["Keyword"].apply(self.clean_keyword)
        initial_count = len(self.df_clean)
        self.df_clean = self.df_clean[self.df_clean["keyword_clean"] != ""]
        self.df_clean = self.df_clean.drop_duplicates(subset=["keyword_clean"])
        removed = initial_count - len(self.df_clean)
        self._update_progress(
            f"Preprocessing termine: {len(self.df_clean):,} mots-cles ({removed} supprimes)", 15
        )

    def lemmatize_keywords(self):
        self._update_progress("Lemmatisation des mots-cles", 17)

        if self.nlp is None:
            self.df_clean["keyword_processed"] = self.df_clean["keyword_clean"]
            self._update_progress("Lemmatisation ignoree (modele spaCy absent)", 25)
            return

        def lemmatize_text(text):
            doc = self.nlp(text)
            tokens = [
                token.lemma_
                for token in doc
                if token.text not in STOPWORDS_FR
                and len(token.text) > 2
                and not token.is_punct
            ]
            return " ".join(tokens)

        batch_size = 1000
        processed_keywords = []
        total = len(self.df_clean)
        for i in range(0, total, batch_size):
            batch = self.df_clean["keyword_clean"].iloc[i : i + batch_size].tolist()
            processed_batch = [lemmatize_text(kw) for kw in batch]
            processed_keywords.extend(processed_batch)
            pct = 17 + int((i + len(processed_batch)) / total * 8)
            self.job_state.progress_pct = min(pct, 25)

        self.df_clean["keyword_processed"] = processed_keywords
        self.df_clean = self.df_clean[self.df_clean["keyword_processed"] != ""]
        self._update_progress(f"Lemmatisation terminee: {len(self.df_clean):,} mots-cles", 25)

    def create_embeddings(self):
        self._update_progress("Creation des embeddings semantiques", 27)
        keywords = self.df_clean["keyword_processed"].tolist()
        self.embeddings = self.model.encode(keywords, show_progress_bar=False, batch_size=32)
        self._update_progress(f"Embeddings crees: {self.embeddings.shape}", 60)

    def reduce_dimensions(self, n_components=2):
        self._update_progress("Reduction de dimensionnalite (UMAP)", 62)
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=15,
            min_dist=0.1,
            metric="cosine",
            random_state=42,
        )
        self.umap_embeddings = reducer.fit_transform(self.embeddings)
        self._update_progress(f"UMAP termine: {self.umap_embeddings.shape}", 75)

    def find_optimal_clusters(self, max_k=None):
        self._update_progress("Recherche du nombre optimal de clusters", 76)
        n_samples = len(self.umap_embeddings)
        if max_k is None:
            max_k = min(int(np.sqrt(n_samples)), 100)
        max_k = max(max_k, 10)
        k_range = range(2, max_k + 1)
        inertias = []
        silhouettes = []

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
            kmeans.fit(self.umap_embeddings)
            inertias.append(kmeans.inertia_)
            if k <= 50:
                sil_score = silhouette_score(self.umap_embeddings, kmeans.labels_)
                silhouettes.append(sil_score)

        try:
            kneedle = KneeLocator(list(k_range), inertias, curve="convex", direction="decreasing")
            elbow_k = kneedle.elbow if kneedle.elbow else max_k // 2
        except Exception:
            elbow_k = max_k // 2

        if silhouettes:
            best_sil_idx = np.argmax(silhouettes)
            best_sil_k = list(k_range)[best_sil_idx]
        else:
            best_sil_k = elbow_k

        self.optimal_k = max(int((elbow_k + best_sil_k) / 2), 5)

        # Save elbow chart
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(list(k_range), inertias, "bo-", linewidth=2, markersize=4)
        plt.axvline(x=elbow_k, color="r", linestyle="--", label=f"Coude (K={elbow_k})")
        plt.axvline(x=self.optimal_k, color="g", linestyle="--", label=f"Optimal (K={self.optimal_k})")
        plt.xlabel("Nombre de clusters (K)")
        plt.ylabel("Inertie")
        plt.title("Methode du Coude")
        plt.legend()
        plt.grid(True, alpha=0.3)

        if silhouettes:
            plt.subplot(1, 2, 2)
            plt.plot(list(k_range)[: len(silhouettes)], silhouettes, "go-", linewidth=2, markersize=4)
            plt.axvline(x=best_sil_k, color="r", linestyle="--", label=f"Max (K={best_sil_k})")
            plt.xlabel("Nombre de clusters (K)")
            plt.ylabel("Score Silhouette")
            plt.title("Score Silhouette par K")
            plt.legend()
            plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(self.output_dir, "optimal_k_analysis.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        self._update_progress(f"K optimal: {self.optimal_k} (coude={elbow_k}, silhouette={best_sil_k})", 80)
        return self.optimal_k

    def perform_clustering(self):
        n_clusters = self.n_clusters
        if n_clusters is None:
            n_clusters = self.find_optimal_clusters()
        self._update_progress(f"Clustering KMeans (K={n_clusters})", 82)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
        self.clusters = kmeans.fit_predict(self.umap_embeddings)
        self.df_clean["cluster"] = self.clusters
        silhouette = silhouette_score(self.umap_embeddings, self.clusters)
        self._update_progress(
            f"{len(set(self.clusters))} clusters crees (silhouette={silhouette:.3f})", 85
        )

    def analyze_clusters(self):
        self._update_progress("Analyse des clusters", 87)
        cluster_stats = []
        for cluster_id in sorted(self.df_clean["cluster"].unique()):
            cluster_data = self.df_clean[self.df_clean["cluster"] == cluster_id]
            tfidf = TfidfVectorizer(max_features=10, ngram_range=(1, 2))
            try:
                tfidf.fit_transform(cluster_data["keyword_processed"])
                top_words = tfidf.get_feature_names_out()[:5]
            except Exception:
                top_words = []

            stats = {
                "Cluster": f"Cluster {cluster_id}",
                "Nombre_KW": len(cluster_data),
                "Mots_cles_representatifs": ", ".join(top_words) if len(top_words) > 0 else "N/A",
                "Volume_moyen": cluster_data["Search Volume"].mean() if "Search Volume" in cluster_data.columns else 0,
                "Difficulte_moyenne": cluster_data["Keyword Diff CPC"].mean() if "Keyword Diff CPC" in cluster_data.columns else 0,
                "Position_moyenne": cluster_data["Position"].mean() if "Position" in cluster_data.columns else 0,
                "Trafic_moyen": cluster_data["Traffic"].mean() if "Traffic" in cluster_data.columns else 0,
                "Exemples_KW": " | ".join(cluster_data["Keyword"].head(3).tolist()),
            }
            cluster_stats.append(stats)

        self.cluster_analysis = pd.DataFrame(cluster_stats)
        self._update_progress(f"{len(self.cluster_analysis)} clusters analyses", 90)

    def visualize_clusters(self):
        self._update_progress("Generation des visualisations", 91)

        # Interactive plotly scatter
        fig = px.scatter(
            self.df_clean,
            x=self.umap_embeddings[:, 0],
            y=self.umap_embeddings[:, 1],
            color=self.df_clean["cluster"].astype(str),
            hover_data=["Keyword"]
            + [c for c in ["Search Volume", "Position"] if c in self.df_clean.columns],
            title="Clustering Semantique des Mots-Cles SEO (KMeans)",
            labels={"x": "UMAP 1", "y": "UMAP 2", "color": "Cluster"},
            width=1200,
            height=800,
        )
        fig.update_traces(marker=dict(size=5, opacity=0.6))
        fig.write_html(os.path.join(self.output_dir, "clusters_visualization.html"))

        # Distribution bar chart
        plt.figure(figsize=(12, 6))
        cluster_counts = self.df_clean["cluster"].value_counts().sort_index()
        plt.bar(range(len(cluster_counts)), cluster_counts.values, color="steelblue", alpha=0.7)
        plt.xlabel("Cluster ID")
        plt.ylabel("Nombre de mots-cles")
        plt.title("Distribution des Mots-Cles par Cluster")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            os.path.join(self.output_dir, "cluster_distribution.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # Heatmap
        if len(self.cluster_analysis) > 0:
            plt.figure(figsize=(12, 8))
            metrics_df = self.cluster_analysis[
                ["Cluster", "Volume_moyen", "Difficulte_moyenne", "Position_moyenne"]
            ].set_index("Cluster")
            metrics_df = metrics_df.head(20)
            sns.heatmap(metrics_df.T, annot=True, fmt=".1f", cmap="YlOrRd")
            plt.title("Metriques SEO par Cluster (Top 20)")
            plt.tight_layout()
            plt.savefig(
                os.path.join(self.output_dir, "cluster_metrics_heatmap.png"),
                dpi=300,
                bbox_inches="tight",
            )
            plt.close()

        self._update_progress("Visualisations generees", 95)

    def export_results(self):
        self._update_progress("Export des resultats Excel", 96)
        output_path = os.path.join(self.output_dir, "resultats_clustering_seo.xlsx")
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            export_df = self.df_clean.copy()
            export_df["cluster_name"] = export_df["cluster"].apply(lambda x: f"Cluster {x}")
            export_df.to_excel(writer, sheet_name="Donnees_Clusterisees", index=False)
            if self.cluster_analysis is not None:
                self.cluster_analysis.to_excel(writer, sheet_name="Analyse_Clusters", index=False)
            stats = pd.DataFrame(
                {
                    "Metrique": [
                        "Total mots-cles",
                        "Nombre de clusters",
                        "Taille moyenne",
                        "Taille min",
                        "Taille max",
                        "K optimal",
                    ],
                    "Valeur": [
                        len(self.df_clean),
                        len(self.df_clean["cluster"].unique()),
                        self.df_clean.groupby("cluster").size().mean(),
                        self.df_clean.groupby("cluster").size().min(),
                        self.df_clean.groupby("cluster").size().max(),
                        self.optimal_k if self.optimal_k else "N/A",
                    ],
                }
            )
            stats.to_excel(writer, sheet_name="Statistiques", index=False)
        self._update_progress("Export termine", 100)

    def _build_summary(self) -> dict:
        n_clusters = len(set(self.clusters))
        return {
            "total_keywords": len(self.df),
            "keywords_after_cleaning": len(self.df_clean),
            "num_clusters": n_clusters,
            "optimal_k": self.optimal_k,
            "files_generated": [
                "resultats_clustering_seo.xlsx",
                "clusters_visualization.html",
                "cluster_distribution.png",
                "cluster_metrics_heatmap.png",
                "optimal_k_analysis.png",
            ],
        }

    def run_pipeline(self):
        """Run the full clustering pipeline. Called from a background thread."""
        self.job_state.status = "processing"
        try:
            self.load_data()
            self._check_cancelled()

            self.preprocess_keywords()
            self._check_cancelled()

            self.lemmatize_keywords()
            self._check_cancelled()

            self.create_embeddings()
            self._check_cancelled()

            self.reduce_dimensions()
            self._check_cancelled()

            self.perform_clustering()
            self._check_cancelled()

            self.analyze_clusters()
            self._check_cancelled()

            self.visualize_clusters()
            self._check_cancelled()

            self.export_results()

            self.job_state.status = "completed"
            self.job_state.result_summary = self._build_summary()

        except CancelledException:
            self.job_state.status = "cancelled"
            logger.info(f"Job {self.job_state.job_id} cancelled")
        except Exception as e:
            self.job_state.status = "failed"
            self.job_state.error = str(e)
            logger.exception(f"Pipeline failed for job {self.job_state.job_id}")


def run_clustering_job(job_state: JobState, excel_path: str, output_dir: str, ml_models, n_clusters=None):
    """Entry point called by TaskManager.submit_job()."""
    clusterer = SEOKeywordClusterer(
        excel_path=excel_path,
        output_dir=output_dir,
        ml_models=ml_models,
        job_state=job_state,
        n_clusters=n_clusters,
    )
    clusterer.run_pipeline()
