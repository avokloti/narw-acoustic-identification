import os # for parsing files
import numpy as np # for numerical calculations
import pandas as pd # for working with csv files and data frames
from matplotlib import pyplot as plt # for plotting
import seaborn as sns # for prettier plotting
import soundfile as sf # for opening and writing audio files
import librosa # for audio processing
import scipy # for signal processing
from sklearn.svm import SVC, LinearSVC # for the support vector classifier
from sklearn.dummy import DummyClassifier # for the dummy classifier (baseline)
import umap # for dimensionality reduction
from matplotlib.offsetbox import OffsetImage, AnnotationBbox # for plotting


# using BirdNET command-line interface or GUI?
GUI = False

## ------------------------------------------------------------------------------------ ##
## Bandpass filter.
## ------------------------------------------------------------------------------------ ##
def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    cutoff = 2 * np.array([lowcut, highcut]) / fs
    b, a = scipy.signal.butter(order, cutoff, btype='band', analog=False)
    y = scipy.signal.filtfilt(b, a, data)
    return y

## ------------------------------------------------------------------------------------ ##
## Highpass filter.
## ------------------------------------------------------------------------------------ ##
def butter_highpass_filter(data, cut, fs, order=5):
    cutoff = 2 * cut / fs
    b, a = scipy.signal.butter(order, cutoff, btype='high', analog=False)
    y = scipy.signal.filtfilt(b, a, data)
    return y

## ------------------------------------------------------------------------------------ ##
## Convert linear units to decibels.
## ------------------------------------------------------------------------------------ ##
def logTransform(spec, scale=10**(-5)):
    return 20 * np.log10(spec + scale * np.ones(spec.shape))

## ------------------------------------------------------------------------------------ ##
## Standardize audio sample to 3 seconds by cropping or zero-padding.
## ------------------------------------------------------------------------------------ ##
def standardizeDuration(y, sr, duration=3):
    if (len(y)/sr > duration):
        y = y[0:int(duration * sr)]
    else:
        y = np.hstack((y, np.zeros(int(duration * sr) - len(y))))
    
    return y

## ------------------------------------------------------------------------------------ ##
## Nomalize amplitude to be within [-1, 1].
## ------------------------------------------------------------------------------------ ##
def scaleAmplitude(y):
    return y/np.max(np.abs(y))

## --------------------------------------------------------- ##
## Perform denoising on the given spectrogram.
## --------------------------------------------------------- ##
def spectralSubtraction(spec, noise_spectrum):
    # get the phase and magnitude of the spectrogram
    phase = np.angle(spec)
    magnitude = np.abs(spec)

    # subtract the noise spectrum from each column, capped at 0
    magnitude = np.maximum(magnitude.T - noise_spectrum, 0).T

    # subtract the mean row and column values, capped at 0
    magnitude = np.maximum(magnitude - np.mean(magnitude, axis=0), 0)
    magnitude = np.maximum(magnitude.T - np.mean(magnitude, axis=1), 0).T

    # make a new spectrogram in which magnitudes have been modified but the phase is maintained
    new_spec = np.empty(shape=spec.shape, dtype=np.complex128)
    new_spec.real = magnitude * np.cos(phase)
    new_spec.imag = magnitude * np.sin(phase)
    return new_spec

## ------------------------------------------------------------------------------------ ##
## Convert a spectrogram back to an audio file at a 2 kHz sampling rate.
## ------------------------------------------------------------------------------------ ##
def audioFromSpec(spec, original_nf, i_cutoff_min, i_cutoff_max):
    full_spec = np.zeros((original_nf, spec.shape[1]), dtype=np.complex128)
    full_spec[i_cutoff_min:i_cutoff_max, :] = spec
    _, s = scipy.signal.istft(full_spec, fs=2000, nperseg=256)
    return s

## ------------------------------------------------------------------------------------ ##
## Calculate a spectrogram.
## ------------------------------------------------------------------------------------ ##
def spectrogram(call, sr, nperseg=256, freq_cutoff_min = 50, freq_cutoff_max = 500):
    # filter signal, normalize slightly, crop or lengthen to 3 sec, and resave with a higher sampling rate
    call = call[int(sr * 0.1):-int(sr * 0.1)]
    call = call - np.mean(call)

    # calculate spectrogram
    freqs, inds, spec = scipy.signal.stft(call, fs=sr, nperseg=nperseg)
    original_nf = len(freqs)
    
    i_cutoff_max = np.where(freqs > freq_cutoff_max)[0][0]
    i_cutoff_min = np.where(freqs <= freq_cutoff_min)[0][0]

    spec = spec[i_cutoff_min:i_cutoff_max,:]
    freqs = freqs[i_cutoff_min:i_cutoff_max]

    return freqs, inds, spec, original_nf, i_cutoff_min, i_cutoff_max

## ------------------------------------------------------------------------------------ ##
## Shift frequency up with complex modulation.
## ------------------------------------------------------------------------------------ ##
def shiftFrequency(signal, sr, frequency_shift, new_sr = 24000, frequency_lower=50, frequency_upper=500):
    # check for risk of aliasing
    assert(new_sr > (frequency_upper + frequency_shift) * 2)

    # resample to new frequency range
    signal = librosa.resample(signal, orig_sr = sr, target_sr = new_sr)

    # shift
    n = np.arange(len(signal))
    shifting_wave = np.exp(-1j * 2 * np.pi * frequency_shift * n / new_sr)
    demod = np.real(signal * shifting_wave)

    # filter
    demod = butter_highpass_filter(demod, frequency_shift + frequency_lower, new_sr, order=10)

    return demod, new_sr

## ------------------------------------------------------------------------------------------ ##
## Read in the embeddings .txt files from a folder along with the metadata in their filenames.
## ------------------------------------------------------------------------------------------ ##
def readEmbeddings(folder):
    # prepare empty lists for everything we are reading in
    embeddings = []
    labels = []
    filenames = []
    audio_filenames = []
    call_indicator = []
    nametags = []

    # read all txt files in folder
    files = os.listdir(folder)
    files = [f for f in files if f.endswith('.txt')]   

    # iterate through all files
    for file in files:
        em = pd.read_csv(folder + file, header=None)

        if GUI:
            embeddings.append(np.ravel(em.values))
            audio_filenames.append(file.split('_0.0')[0] + '.wav')
        else:
            em.iloc[0, 0] = em.iloc[0, 0].split('\t')[2]
            embeddings.append(em.iloc[0,:])
            audio_filenames.append(file.replace('.birdnet.embeddings.txt', '.wav'))

        labels.append(file.split('_')[0])
        filenames.append(folder + '/' + file)
        call_indicator.append('call' in file)
        nametags.append(file[0:5])

    # reshape some of these values into arrays that are easier to work with
    embeddings = np.squeeze(np.array(embeddings))
    call_indicator = np.array(call_indicator)
    labels = np.array(labels)
    nametags = np.array(nametags)

    return embeddings, call_indicator, labels, nametags, filenames, audio_filenames

## ------------------------------------------------------------------------------------ ##
## Convert linear units to decibels.
## ------------------------------------------------------------------------------------ ##
def logTransform(spec, scale=10**(-5)):
    return 20 * np.log10(spec + scale * np.ones(spec.shape))

## ------------------------------------------------------------------------------------ ##
## Standardize audio sample to 3 seconds by cropping or zero-padding.
## ------------------------------------------------------------------------------------ ##
def standardize3Sec(y, sr, duration=3):
    if (len(y)/sr > duration):
        y = y[0:int(duration * sr)]
    else:
        y = np.hstack((y, np.zeros(int(duration * sr) - len(y))))
    
    return y

## ------------------------------------------------------------------------------------------ ##
## Read in the embeddings .txt files from a folder along with the metadat in their filenames.
## ------------------------------------------------------------------------------------------ ##
def runCrossValidationClassification(features, labels, filenames, classifier, PLOT=False):
    # make the dummy classifier
    dummy = DummyClassifier(strategy='most_frequent', random_state=20)
    dummy.fit(features, labels) # fit here to avoid issues (see footnote *)

    # size of dataset
    unique_ids = np.unique(labels)
    num_calls = len(features)

    # prepare variables for storing accuracies
    overall_accuracy = 0
    dummy_accuracy = 0
    confusion_matrix = {unique_id: {i:0 for i in unique_ids} for unique_id in unique_ids}
    output = {}

    # perform cross-validation by iterating through all calls
    for row in range(num_calls):

        # withhold one call
        features_without_row = np.delete(features, row, axis=0)
        labels_without_row = np.delete(labels, row, axis=0)

        # this line trains, or fits, the classifier to the training data
        classifier.fit(features_without_row, labels_without_row)

        # score and make confusion matrix
        prediction = classifier.predict(features[row].reshape(1, -1))
        confusion_matrix[labels[row]][prediction[0]] += 1
        output[filenames[row]] = (prediction[0] == labels[row])

        # if prediction matches the label, we increment accuracy
        if prediction[0] == labels[row]:
            overall_accuracy += 1
        
        # also evaluate dummy performance
        dummy_accuracy += dummy.score(features[row].reshape(1, -1), [labels[row]])
    
    # print some metrics for this run
    print('Accuracy: %d/%d = %d percent --- Dummy accuracy: %d percent' % (overall_accuracy, num_calls, overall_accuracy/len(labels) * 100, dummy_accuracy/len(labels) * 100))

    # use the PLOT parameter to see the confusion matrix
    if (PLOT):
        sns.heatmap(np.round(pd.DataFrame(confusion_matrix)/pd.DataFrame(confusion_matrix).sum(axis=0), 2), annot=True, vmax=1, cmap="turbo")
        plt.xlabel('True Label')
        plt.ylabel('Classified as...')
        pd.DataFrame(confusion_matrix)
    
    # return performance metrics
    return overall_accuracy, dummy_accuracy, confusion_matrix, output

# (*) The dummy classifier is fit early because the "most frequent" strategy can curiously conflict with leave-one-out
# cross-validation. For instance, imagine that there is an even (50/50) split between classes A and B. As soon as we leave
# out one point from class A, class B becomes more frequent, and the dummy classifier predicts class B. If we leave out a point
# from class B, the classifier will always predict A. In total, it will have a LOO-CV accuracy of 0.


## -------------------------------------------------------------------------------------------------------- ##
## Calculate accuracies for a particular group and threshold level, for both call and noise datasets.
## -------------------------------------------------------------------------------------------------------- ##
def getAccuracies(project_folder, group, threshold):
    # define folder
    embeddings_folder = project_folder + 'Embeddings/%s/%s/' % (group, str(threshold))

    # read in embeddings
    embeddings, call_indicator, labels, nametags, filenames, audio_filenames = readEmbeddings(embeddings_folder)

    # calculate call and noise accuracies and print output
    print('\n-------------------------------------')
    print(group + ' -- Denoising threshold = ' + str(threshold))
    print('-------------------------------------')
    print('Calls  |  ', end='')
    overall_accuracy_calls, dummy_accuracy_calls, confusion_matrix_calls, output_calls = runCrossValidationClassification(embeddings[call_indicator], labels[call_indicator], nametags[call_indicator], SVC(kernel='linear'))
    print('Noise  |  ', end='')
    overall_accuracy_noise, dummy_accuracy_noise, confusion_matrix_noise, output_noise = runCrossValidationClassification(embeddings[~call_indicator], labels[~call_indicator], nametags[~call_indicator], SVC(kernel='linear'))
    
    return overall_accuracy_calls/len(labels[call_indicator]), overall_accuracy_noise/len(labels[~call_indicator]), dummy_accuracy_calls/len(labels[call_indicator]), dummy_accuracy_noise/len(labels[call_indicator])


## -------------------------------------------------------------------------------------------------------- ##
## Project embeddings to 2D with UMAP, and draw a scatterplot showing spectrograms at their 2D locations.
## -------------------------------------------------------------------------------------------------------- ##
def drawPlot(embeddings, specs, labels, call_indicator, unique_labels, colors, shape):
    um = umap.UMAP(n_components=2, random_state=42)
    umap_points = um.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(umap_points[:, 0], umap_points[:, 1])

    for l in unique_labels:
        ax.scatter(umap_points[0, 0], umap_points[0, 1], c=colors[l], label=l)

    for i in range(umap_points.shape[0]):
        img = np.reshape(specs[i], shape)
        if not call_indicator[i]:
            img = img[:,0:shape[1]//2]
    
        img[img < -80] = -80
        img[img > -10] = -10
        ab = AnnotationBbox(OffsetImage(np.flipud(img.astype(float)), zoom=0.4), (umap_points[i, 0], umap_points[i, 1]),
                            frameon=True, bboxprops = dict(edgecolor=colors[labels[i]], linewidth=2))
        ax.add_artist(ab)

    plt.xlabel('UMAP Dimension 1', fontsize=14)
    plt.ylabel('UMAP Dimension 2', fontsize=14)
    plt.legend(fontsize=12)
    plt.tight_layout()


## -------------------------------------------------------------------------------------------------------- ##
## Generate random pink noise for a given duration and sampling rate, representing ambient ocean noise conditions.
## -------------------------------------------------------------------------------------------------------- ##
def generateRandomPinkNoise(duration, sr):
    # random exponent
    random_exponent = np.random.uniform(0.5, 1.5)

    # make magnitude
    freqs = np.arange(0, duration * sr // 2)
    magnitude = 1/(np.abs(freqs) + 100)**random_exponent

    # make random phases and convert back to time domain
    half_phase = np.random.uniform(0, 2 * np.pi, len(freqs))

    # fill in all phases
    phases = np.concat(([0], half_phase, -half_phase[::-1]))
    magnitude = np.concat(([0], magnitude, magnitude[::-1]))
    
    # make spectrum
    new_spectrum = magnitude * np.exp(1j * phases)
    
    # invert
    signal = np.fft.ifft(new_spectrum)

    # check that imaginary part is very small relative to real part
    if np.linalg.norm(signal.real)/np.linalg.norm(signal.imag) < 50:
        print(np.linalg.norm(signal.real), np.linalg.norm(signal.imag))
        raise ValueError('Imaginary part is suspiciously large')

    # take real part
    signal = np.real(signal)

    # center on 0
    signal = signal - np.mean(signal)

    return signal