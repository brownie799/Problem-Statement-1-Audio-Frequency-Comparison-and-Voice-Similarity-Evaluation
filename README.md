import librosa
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import cosine
from google.colab import files
import IPython.display as ipd
import warnings
warnings.filterwarnings('ignore')

print("🚀 Advanced Audio Analysis Ready!")

# ===== UPLOAD AUDIO FILES =====
uploaded = files.upload()
audio1_path = list(uploaded.keys())[0]
audio2_path = list(uploaded.keys())[1]
print(f"✅ Loaded: {audio1_path} & {audio2_path}")

# ===== ADVANCED AUDIO PREPROCESSING =====
def load_and_preprocess(file_path, sr=22050, duration=30):
    y, sr = librosa.load(file_path, sr=sr, duration=duration)
    y = y / np.max(np.abs(y))  # Normalize
    return y, sr

y1, sr = load_and_preprocess(audio1_path)
y2, sr = load_and_preprocess(audio2_path)
print(f"Audio 1: {len(y1)/sr:.1f}s | Audio 2: {len(y2)/sr:.1f}s")

# ===== STFT & SPECTROGRAM COMPUTATION =====
n_fft = 2048
hop_length = 512
D1 = librosa.stft(y1, n_fft=n_fft, hop_length=hop_length)
D2 = librosa.stft(y2, n_fft=n_fft, hop_length=hop_length)
S1_db = librosa.amplitude_to_db(np.abs(D1), ref=np.max)
S2_db = librosa.amplitude_to_db(np.abs(D2), ref=np.max)

# ===== FEATURE EXTRACTION (Advanced) =====
def extract_comprehensive_features(y, sr):
    spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft)
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    return {
        'centroid': np.mean(spectral_centroids),
        'bandwidth': np.mean(spectral_bandwidth),
        'rolloff': np.mean(spectral_rolloff),
        'mfccs': np.mean(mfccs, axis=1),
        'chroma': np.mean(chroma, axis=1),
        'zcr': np.mean(zcr),
        'spectral_centroids': spectral_centroids,
        'spectral_contrast': np.mean(spectral_contrast, axis=1)
    }

features1 = extract_comprehensive_features(y1, sr)
features2 = extract_comprehensive_features(y2, sr)

# ===== ADVANCED SIMILARITY METRICS =====
def compute_multi_metric_similarity(f1, f2):
    mfcc_sim = 1 - cosine(f1['mfccs'], f2['mfccs'])
    chroma_sim = 1 - cosine(f1['chroma'], f2['chroma'])
    spectral_sim = 1 - cosine(f1['spectral_contrast'], f2['spectral_contrast'])

    overall = (0.5*mfcc_sim + 0.2*chroma_sim + 0.2*spectral_sim +
               0.1*(1 - abs(f1['zcr'] - f2['zcr'])))

    return {
        'MFCC': mfcc_sim, 'Chroma': chroma_sim, 'Spectral': spectral_sim, 'Overall': overall
    }

similarity_scores = compute_multi_metric_similarity(features1, features2)

# ===== SINGLE COMPREHENSIVE FREQUENCY GRAPH =====
plt.style.use('default')
fig = plt.figure(figsize=(20, 14), facecolor='white')

# 1. DUAL SPECTROGRAM OVERLAY (MAIN PANEL)
ax1 = plt.subplot2grid((4, 4), (0, 0), colspan=4)
min_frames = min(S1_db.shape[1], S2_db.shape[1])
time_axis = np.linspace(0, min_frames*hop_length/sr, min_frames)

img1 = ax1.imshow(S1_db[:, :min_frames], aspect='auto', origin='lower',
                  extent=[0, time_axis[-1], 0, sr/2], cmap='Blues', alpha=0.6)
img2 = ax1.imshow(S2_db[:, :min_frames], aspect='auto', origin='lower',
                  extent=[0, time_axis[-1], 0, sr/2], cmap='Reds', alpha=0.6)

ax1.set_xlabel('Time (s)', fontsize=12)
ax1.set_ylabel('Frequency (Hz)', fontsize=12)
ax1.set_title('🎵 DUAL FREQUENCY SPECTROGRAM OVERLAY\nAudio 1 (Blue) vs Audio 2 (Red)',
              fontsize=16, fontweight='bold', pad=20)
ax1.set_ylim(0, 8000)

# 2. MEAN SPECTRAL ENVELOPE
ax2 = plt.subplot2grid((4, 4), (1, 0), colspan=2)
freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
mean_spec1 = np.mean(np.abs(D1)[:, :min_frames], axis=1)
mean_spec2 = np.mean(np.abs(D2)[:, :min_frames], axis=1)

ax2.semilogx(freqs, 20*np.log10(mean_spec1/np.max(mean_spec1)+1e-8),
             'b-', linewidth=3, label='Audio 1', alpha=0.9)
ax2.semilogx(freqs, 20*np.log10(mean_spec2/np.max(mean_spec2)+1e-8),
             'r--', linewidth=3, label='Audio 2', alpha=0.9)
ax2.set_xlabel('Frequency (Hz)')
ax2.set_ylabel('Normalized Magnitude (dB)')
ax2.set_title('📊 MEAN SPECTRAL ENVELOPE COMPARISON', fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xlim(20, 8000)

# 3. SPECTRAL CENTROID TRACKING
ax3 = plt.subplot2grid((4, 4), (1, 2), colspan=2)
# Fix: Pass the magnitude spectrogram (np.abs(D)) instead of the dB-scaled spectrogram (S_db)
centroid1 = librosa.feature.spectral_centroid(S=np.abs(D1), sr=sr, hop_length=hop_length)[0][:min_frames]
centroid2 = librosa.feature.spectral_centroid(S=np.abs(D2), sr=sr, hop_length=hop_length)[0][:min_frames]

ax3.plot(time_axis, centroid1, 'b-', linewidth=2.5, label='Audio 1', alpha=0.9)
ax3.plot(time_axis, centroid2, 'r--', linewidth=2.5, label='Audio 2', alpha=0.9)
ax3.fill_between(time_axis, centroid1*0.95, centroid1*1.05, alpha=0.2, color='blue')
ax3.fill_between(time_axis, centroid2*0.95, centroid2*1.05, alpha=0.2, color='red')
ax3.set_xlabel('Time (s)')
ax3.set_ylabel('Spectral Centroid (Hz)')
ax3.set_title('🎛️ FREQUENCY CENTER EVOLUTION', fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. SIMILARITY HEATMAP
ax4 = plt.subplot2grid((4, 4), (2, 0), colspan=2, rowspan=2)
metrics = ['MFCC', 'Chroma', 'Spectral', 'Overall']
scores = [similarity_scores[m] for m in metrics]
sns.heatmap([scores], annot=True, cmap='RdYlGn', vmin=0, vmax=1,
            xticklabels=['Similarity'], yticklabels=metrics, cbar_kws={'label': 'Score'},
            annot_kws={'size': 14, 'weight': 'bold'})
ax4.set_title('🔥 FEATURE SIMILARITY MATRIX', fontweight='bold', pad=20)

# 5. FINAL SIMILARITY DASHBOARD
ax5 = plt.subplot2grid((4, 4), (2, 2), colspan=2)
colors = ['green' if s > 0.7 else 'orange' if s > 0.4 else 'red' for s in scores]
bars = ax5.bar(metrics, scores, color=colors, alpha=0.8, edgecolor='black', linewidth=2)

ax5.set_ylabel('Similarity Score', fontsize=12)
ax5.set_title(f'🎯 FINAL VOICE SIMILARITY\nOVERALL: {similarity_scores["Overall"]:.3f}',
              fontweight='bold', fontsize=14, pad=20)
ax5.set_ylim(0, 1.1)

for bar, score in zip(bars, scores):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{score:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=12)

# 6. MFCC COMPARISON
ax6 = plt.subplot2grid((4, 4), (3, 2), colspan=2)
mfcc1 = features1['mfccs'][:8]
mfcc2 = features2['mfccs'][:8]
x = np.arange(len(mfcc1))
width = 0.35
ax6.bar(x - width/2, mfcc1, width, label='Audio 1', alpha=0.8, color='skyblue')
ax6.bar(x + width/2, mfcc2, width, label='Audio 2', alpha=0.8, color='salmon')
ax6.set_xlabel('MFCC Coefficient')
ax6.set_ylabel('Amplitude')
ax6.set_title('🎤 VOICE TIMBRE (MFCC) COMPARISON', fontweight='bold')
ax6.legend()
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('🎵_FINAL_FREQUENCY_ANALYSIS.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.show()

# ===== FINAL RESULTS =====
print("\n" + "="*80)
print("🎉 PROJECT COMPLETE - ADVANCED AUDIO ANALYSIS")
print(f"📊 Overall Voice Similarity: {similarity_scores['Overall']:.3f}")
print(f"🔍 Status: {'🟢 VERY SIMILAR' if similarity_scores['Overall']>0.8 else '🟡 SIMILAR' if similarity_scores['Overall']>0.6 else '🔴 DIFFERENT'}")
print("💾 Saved: '🎵_FINAL_FREQUENCY_ANALYSIS.png' (300 DPI)")
print("="*80)

# Audio playback
print("\n🎵 PLAYBACK:")
ipd.display(ipd.Audio(y1, rate=sr, autoplay=False))
ipd.display(ipd.Audio(y2, rate=sr, autoplay=False))
