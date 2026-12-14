#!/usr/bin/env python

#############################################################################
######   POPSTAR software for detecting fitness signaling in music
######   produced by Dr. Gregory A. Babbitt
######   and students at the Rochester Instituteof Technology in 2025.
######   Offered freely without guarantee.  License under GPL v3.0
#############################################################################


import getopt, sys # Allows for command line arguments
import os
import shutil
import pandas as pd
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
#from plotnine.data import mpg
from scipy.io import wavfile
from scipy import signal
from scipy.signal import find_peaks
from statsmodels.tsa.stattools import acf
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.tsaplots import plot_pacf
from statsmodels.tsa.stattools import pacf
from statsmodels.tsa.stattools import adfuller
### peak parameters ###
HT = 0.05  # heigth
WD = None  # width
DIST = 50  # distance
#######################
import math
import random
bootstp = 50
import random as rnd
#import pytraj as pt
#import nglview as nv
from scipy.spatial import distance
from scipy.stats import entropy
from scipy.stats import ks_2samp
from scipy.stats import f_oneway
from sklearn.metrics.cluster import normalized_mutual_info_score
from sklearn.decomposition import TruncatedSVD
from sklearn import metrics
from hurst import compute_Hc, random_walk
import re
# for ggplot
from plotnine import *
from pydub import AudioSegment
import soundfile
import librosa 
import multiprocessing
# IMPORTANT NOTE - run in base conda env, not in atomdance conda env   
################################################################################
'''
inp0 = input("\nChoose 'full' or 'fast' analysis for NVI index (default = full)\n" )
inp00 = input("\nChoose 'trim' if you need to employ audio cutter (recommended for music files) (default = no)\n" )
inp = input("\nName of sound file OR batch folder to analyze (e.g. type 'myfile' NOT 'myfile.wav')\n" )
tm = input("\nEnter the time interval length to analyze (in seconds) (e.g. 30)\n" )

'''
inp0 = "full"
inp00 = "y"
#inp = "test"
#tm = 20 # interval length in seconds

# find number of cores
num_cores = multiprocessing.cpu_count()-2

# read popstar ctl file
infile = open("popstar.ctl", "r")
infile_lines = infile.readlines()
for x in range(len(infile_lines)):
    infile_line = infile_lines[x]
    #print(infile_line)
    infile_line_array = str.split(infile_line, ",")
    header = infile_line_array[0]
    value = infile_line_array[1]
    #print(header)
    #print(value)
    if(header == "name"):
        name = value
        print("my file/folder name is",name)
    if(header == "int"):
        tm = value
        print("my time interval is",tm)
    if(header == "metro"):
        met = value
        print("my metronome option is",met)
    if(header == "fileExt"):
        ext = value
        print("my file extension(s) are",ext)   
infile.close()
 ###### variable assignments ######
inp = ""+name+""
tm = int(tm)
met = ""+met+""
ext = ""+ext+""


if os.path.exists('%s_analysis' % inp):
    print("folder already exists...was this run already done?")
    exit()
if not os.path.exists('%s_analysis' % inp):
        os.mkdir('%s_analysis' % inp)
if not os.path.exists('%s_analysis/intervals' % inp):
        os.mkdir('%s_analysis/intervals' % inp)
if not os.path.exists('%s_analysis/signals' % inp):
        os.mkdir('%s_analysis/signals' % inp) 
################################################################################
#########################   sonogram generator  ################################
################################################################################
#infile= input("\nEnter path/name of input sound file (name.wav)\n")   
#outfile = input("\nEnter path/name of output image file (name.png)\n")
# IMPORTANT NOTE - run in base conda env, not in atomdance conda env  

input1 = "%s.wav" % inp
input1alt = "%s.mp3" % inp
input1alt2 = "%s.mp4" % inp
input2 = "%s.png" % inp
input3 = "%s.dat" % inp
input4 = "%s.txt" % inp
input5 = "%s.jpg" % inp
input6 = "%s_signal.jpg" % inp
input7 = "%s_shortMemoryBoost.wav" % inp
input8 = "%s_longMemoryBoost.wav" % inp
input9 = "%s_shortMemoryBoost.jpg" % inp
input10 = "%s_longMemoryBoost.jpg" % inp

if os.path.isfile(input1):
    print("user input is a .wav file")
    fileORfolder = "file"
    #inp2 = input("Do you want to activate bootstrapping? (y or n)\n")
elif os.path.isfile(input1alt):
    print("user input is a .mp3 file")
    print("converting to .wav format for %s" % inp) 
    song = AudioSegment.from_file(input1alt, format="mp3") 
    song.export(input1, format="wav")
    fileORfolder = "file"
    #inp2 = input("Do you want to activate bootstrapping? (y or n)\n")
elif os.path.isfile(input1alt2):
    print("user input is a .mp4 file")
    print("converting to .wav format for %s" % inp) 
    song = AudioSegment.from_file(input1alt2, format="mp4") 
    song.export(input1, format="wav")
    fileORfolder = "file"
elif os.path.isdir(inp):
    print("user input is a folder")
    fileORfolder = "folder"
    # need conditional here if folder contains mp4 and loop converting copying to .wav as in Video prosessing script
    if(ext == ".mp4"):
        lst = os.listdir(inp) # your directory path
        number_files = len(lst)
        print("number of files")
        print(number_files)
        dir_list = os.listdir(inp)
        print(dir_list)
        for i in range(number_files):    
            # Open an mp3 file 
            filename = dir_list[i]
            print("copying .mp4 file")
            shutil.copy("%s/%s" % (inp,filename), "%s_analysis/%s" % (inp,filename))
            print("converting to .wav format for %s" % inp) 
            song = AudioSegment.from_file("%s/%s" % (inp,filename), format="mp4") 
            my_path = "%s_analysis/%s.wav" % (inp,filename[:-4])
            song.export(my_path, format="wav")
             
else:
    print("Invalid Path")
    exit()
    
#################################################################################
####################  preprocessing     #########################################
#################################################################################

def trim_wav(): 
    print("trimming %s" % input1)
    # Open an mp3 file 
    song = AudioSegment.from_file(input1, format="wav") 
    # start and end time 
    if(inp00 == "trim"):
        start = 2000  # note 1000 = 1 second
        end = -2000
    else:
        start = 100  # note 1000 = 1 second
        end = -100
    # song clip of 10 seconds from starting 
    ftrim = song[start: end] 
    # save file 
    ftrim.export("%s_analysis/trimmed_%s" % (inp, input1), format="wav") 
    print("trimmed %s file is created and saved" % input1)
       
    
def trim_wav_batch(): 
    print("converting to .wav format for %s folder" % inp)
    print("trimming %s" % inp)
    lst = os.listdir(inp) # your directory path
    number_files = len(lst)
    print("number of files")
    print(number_files)
    dir_list = os.listdir(inp)
    print(dir_list)
    for i in range(number_files):    
        # Open an mp3 file 
        filename = dir_list[i]
        #print(filename)
        if os.path.isfile("%s/%s.mp3" % (inp,filename[:-4])):  # if .mp3
            song = AudioSegment.from_file("%s/%s" % (inp,filename), format="mp3") 
        elif os.path.isfile("%s/%s.mp4" % (inp,filename[:-4])):  # if .mp3
            song = AudioSegment.from_file("%s/%s" % (inp,filename), format="mp4") 
        else:  # else if .wav
            song = AudioSegment.from_file("%s/%s" % (inp,filename), format="wav") 
        # start and end time 
        if(inp00 == "trim"):
            start = 2000  # note 1000 = 1 second
            end = -2000
        else:
            start = 100  # note 1000 = 1 second
            end = -100
        # song clip of 10 seconds from starting 
        ftrim = song[start: end] 
        # save file 
        ftrim.export("%s_analysis/%s" % (inp,filename), format="wav") 
        print("trimmed %s is created and saved" % filename)

def time_sample(): 
    print("segmenting %s" % input1)
    print("length of file (seconds)")
    #tm = 20 # interval length in seconds
    file_path = "%s_analysis/trimmed_%s" % (inp,input1)
    song = AudioSegment.from_file("%s_analysis/trimmed_%s" % (inp,input1), format="wav") 
    print(song.duration_seconds)
    dur = song.duration_seconds
    # Estimate the tempo (BPM)
    y, sr = librosa.load(file_path)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo = tempo[0]
    total_beats = (dur/60*tempo)
    beat_int = dur/total_beats
    print("tempo = %s bpm" % tempo)
    print("beat interval = %s sec" % beat_int)
    print("total beats = %s" % total_beats)
    f = open("./popstar.ctl", "a")
    f.write("duration,%s,#song duration (seconds)\n" % dur)
    f.write("tempo,%s,#tempo (bpm)\n" % tempo)
    f.write("beatInt,%s,#beat interval (seconds)\n" % beat_int)
    f.write("ttlBeats,%s,#total number beats in song\n" % total_beats)
    f.close()
    #print(myStop)
    if(met == "no"):
        ints = int(dur*8)-tm  # analyze in 1/8 second fixed sliding window
    #ints = int(dur*4*beat_int)-tm  # analyze fixed sliding window attempting matching beat intervals
    if(met == "yes"):   
        ints = int(total_beats)
    # start and end time 
    for i in range(ints): 
        if(met == "no"):
            start = i*125  # note 250 = 0.125 second fixed window
            end = i*125+tm*1000
        if(met == "yes"):
            start = i*beat_int*1000  # attempt to match beat intervals
            end = i*beat_int*1000+tm*1000
        print("start: %s end: %s" % (start,end))
        # song interval 
        finterval = song[start: end] 
        # save file 
        finterval.export("%s_analysis/intervals/%s_%s" % (inp, i, input1), format="wav") 
        print("interval %s for %s file is created and saved" % (i,input1))

def time_sample_batch(): 
    print("trimming %s" % inp)
    print("converting to .wav format for %s folder" % inp)
    print("trimming %s" % inp)
    lst = os.listdir(inp) # your directory path
    number_files = len(lst)
    print("number of files")
    print(number_files)
    dir_list = os.listdir(inp)
    print(dir_list)
    for i in range(number_files):    
        # Open an mp3 file 
        filename = dir_list[i]
        file_path = "%s/%s" % (inp,filename)
        #print(filename)
        if not os.path.exists('%s_analysis/intervals/%s' % (inp,filename[:-4])):
            os.mkdir('%s_analysis/intervals/%s' % (inp,filename[:-4]))
        #tm = 20 # interval length in seconds
        if os.path.isfile("%s/%s.mp3" % (inp,filename[:-4])):  # if .mp3
            song = AudioSegment.from_file("%s/%s" % (inp,filename), format="mp3") 
        elif os.path.isfile("%s/%s.mp4" % (inp,filename[:-4])):  # if .mp3
            song = AudioSegment.from_file("%s/%s" % (inp,filename), format="mp4") 
        else:  # else if .wav
            song = AudioSegment.from_file("%s/%s" % (inp,filename), format="wav")
        print(song.duration_seconds)
        dur = song.duration_seconds
        # Estimate the tempo (BPM)
        y, sr = librosa.load(file_path)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        #print("tempo = %s" % str(tempo))
        #if(tempo == 0):
        #    continue
        tempo = tempo[0]
        total_beats = (dur/60*tempo)
        beat_int = dur/total_beats
        print("tempo = %s bpm" % tempo)
        print("beat interval = %s sec" % beat_int)
        print("total beats = %s" % total_beats)
        f = open("./popstar.ctl", "a")
        f.write("duration_%s,%s,#song duration (seconds) for %s\n" % (i,dur,filename))
        f.write("tempo_%s,%s,#tempo (bpm) for %s\n" % (i,tempo,filename))
        f.write("beatInt_%s,%s,#beat interval (seconds) for %s\n" % (i,beat_int,filename))
        f.write("ttlBeats_%s,%s,#total number beats in song for %s\n" % (i,total_beats,filename))
        f.close()
        if(met == "no"):
            ints = int(dur*8)-tm  # analyze in 1/8 second fixed sliding window
        #ints = int(dur*4*beat_int)-tm  # analyze fixed sliding window attempting matching beat intervals
        if(met == "yes"):   
            ints = int(total_beats)
        # start and end time 
        for j in range(ints): 
            if(met == "no"):
                start = j*125  # note 250 = 0.125 second fixed window
                end = j*125+tm*1000
            if(met == "yes"):
                start = j*beat_int*1000  # attempt to match beat intervals
                end = j*beat_int*1000+tm*1000
            print("start: %s end: %s" % (start,end))
            # song interval 
            finterval = song[start: end] 
            # save file 
            finterval.export("%s_analysis/intervals/%s/%s_%s.wav" % (inp, filename[:-4], j, inp), format="wav") 
            print("interval %s for %s file is created and saved" % (j, filename))   
            
def create_sonogram_list():   
    folder_path = "%s_analysis/intervals/" % inp
    print(folder_path)
    global file_paths
    file_paths = []
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, "%s" % (filename))
        #print(file_path)
        if os.path.isfile(file_path):
            print("generating sonograms for %s" % (filename))
            file_paths.append(file_path)
    print(file_paths)
    return file_paths
             
def create_sonogram(item):
            # Process the file
            infile = item
            infile_array = infile.split("/")
            infile_segment = infile_array[2]
            fname = infile_segment[:-4]
            print("generating sonograms for %s" % (fname))
            outfile = "%s_analysis/intervals/%s.png" % (inp,fname)
            outfile2 = "%s_analysis/intervals/%s_signal.jpg" % (inp,fname)
            outfile3 = "%s_analysis/signals/signal_%s.jpg" % (inp,fname)
            samplingFrequency, signalData = wavfile.read(infile)
            #print(signalData)
            #print(signalData[:,1])
            if(signalData.ndim != 1):
                signalData = signalData[:,1]
        
            # generate signal plot (time domain)
            mySignal = signalData
            myIndices = []
            for k in range(len(mySignal)):
                myIndex = str(k+1)
                #print("myIndex %s" % myIndex)
                myIndices.append(myIndex)
            myIndices = np.array(myIndices)
            myIndices = myIndices[::100]
            mySignal = mySignal[::100]
            #print(len(mySignal))
            plt.plot(myIndices, mySignal, c = 'b')
            plt.xlabel("TIME")
            plt.ylabel("SIGNAL")
            plt.xticks([]) 
            plt.savefig(outfile2)
            plt.savefig(outfile3)
            plt.close()
    
            #print(samplingFrequency)
            # Matplotlib.pyplot.specgram() function to
   
    
            # generate spectrogram
            plt.specgram(signalData, Fs=samplingFrequency,NFFT=2048)
 
            # Set the title of the plot, xlabel and ylabel
            # and display using show() function
            plt.title("spectrogram for %s" % input1)
            plt.xlabel("TIME")
            plt.ylabel("FREQ")
            plt.savefig(outfile)
            plt.close()
            # export to txt
            ls=plt.specgram(signalData, Fs=samplingFrequency,NFFT=2048)
            #print(ls[0].shape)
            shp = ls[0].shape
            global n_cols
            if(inp0 == 'full'):
                n_cols = shp[1]
            if(inp0 == 'fast' and shp[1] >= 2000):
                n_cols = 2000
            if(inp0 == 'fast' and shp[1] < 2000):
                n_cols = shp[1]   
            #print("number of notes (i.e. columns)")
            #print(n_cols)
            #if(inp0 == 'fast' and shp[1] >= 2000):
            #    print("...NVI will be limited to first 2000 cols")
            with open("%s_analysis/intervals/%s.dat" % (inp,fname), 'w') as ffile:
                for spectros in ls[0]:
                    for spectro in spectros:
                        spectro = round(spectro,4)
                        lline = "%s\t" % spectro
                        #print(lline)
                        ffile.write(lline)
                    # one row written 
                    ffile.write("\n")
                ffile.close
            plt.close()

def create_sonogram_batch_list(): 
    folder_path1 = "%s_analysis/intervals/" % inp
    #print(folder_path1)
    global file_paths
    file_paths = []
    for foldername in os.listdir(folder_path1):
        if not os.path.exists('%s_analysis/signals/%s' % (inp,foldername)):
            os.mkdir('%s_analysis/signals/%s' % (inp,foldername)) 
        folder_path2 = os.path.join(folder_path1, "%s" % (foldername))
        print(folder_path2)
        # Process the file
        print("generating sonograms for %s" % folder_path2)
        global n_cols_array
        n_cols_array = []
        lst = os.listdir(folder_path2) # your directory path
        number_files = len(lst)
        print("number of files")
        print(number_files)
        dir_list = os.listdir(folder_path2)
        #print(dir_list)
        myIndices = []
        for filename in os.listdir(folder_path2):
            file_path = os.path.join(folder_path2, "%s" % (filename))
            #print(file_path)
            if os.path.isfile(file_path):
                print("generating sonograms for %s" % (filename))
                file_paths.append(file_path)
    print(file_paths)
    return file_paths

def create_sonogram_batch(item): 
                infile = item
                infile_array = infile.split("/")
                infile_segment = infile_array[3]
                fname = infile_segment
                folder = infile_array[2]
                fname_append = fname[:-4]
                print("generating sonograms for %s %s" % (folder,fname))
                outfile = "%s_analysis/intervals/%s/%s.png" % (inp,folder,fname)
                outfile2 = "%s_analysis/intervals/%s/%s_signal.jpg" % (inp,folder,fname)
                outfile3 = "%s_analysis/signals/%s/signal_%s.jpg" % (inp,folder,fname_append)
                #infile = file_path
                #input2 = "%s.png" % filename
                #input6 = "%s_signal.jpg" % filename
                #outfile = "%s_analysis/intervals/%s/%s_%s" % (inp,foldername,itr,input2)
                #outfile2 = "%s_analysis/intervals/%s/%s_%s" % (inp,foldername,itr,input6)
                samplingFrequency, signalData = wavfile.read(infile)
                #print(infile)
                #print(signalData[:,1])
                #print(samplingFrequency)
                # Matplotlib.pyplot.specgram() function to
                if(signalData.ndim != 1):
                   signalData = signalData[:,1]
                # generate signal plot (time domain)
                mySignal = signalData
                myIndices = []
                for k in range(len(mySignal)):
                    myIndex = str(k+1)
                    myIndices.append(myIndex)
                myIndices = np.array(myIndices)
                #print(mySignal.ndim)
                #print(myIndices.ndim)
                plt.plot(myIndices, mySignal, c = 'b')
                plt.xlabel("TIME")
                plt.ylabel("SIGNAL")
                plt.xticks([]) 
                plt.savefig(outfile2)
                plt.savefig(outfile3)
                plt.close()
        
                # generate spectrogram
                #print(len(signalData))
                plt.specgram(signalData, Fs=samplingFrequency,NFFT=2048)
 
                # Set the title of the plot, xlabel and ylabel
                # and display using show() function
                plt.title("spectrogram for %s" % infile)
                plt.xlabel("TIME")
                plt.ylabel("FREQ")
                plt.savefig(outfile)
                plt.close()
                # export to txt
                ls=plt.specgram(signalData, Fs=samplingFrequency,NFFT=2048)
                #print(ls[0].shape)
                shp = ls[0].shape
                global n_cols
                if(inp0 == 'full'):
                    n_cols = shp[1]
                if(inp0 == 'fast' and shp[1] >= 2000):
                    n_cols = 2000
                if(inp0 == 'fast' and shp[1] < 2000):
                    n_cols = shp[1] 
                #print("generating sonogram for %s" % filename)
                #print("number of notes (i.e. columns)")
                #print(n_cols)
                #if(inp0 == 'fast' and shp[1] >= 2000):
                #    print("...NVI will be limited to first 2000 cols")
                n_cols_array.append(n_cols)
                #input3 = "%s.dat" % filename
                with open("%s_analysis/intervals/%s/%s.dat" % (inp,folder,fname), 'w') as ffile:
                    for spectros in ls[0]:
                        for spectro in spectros:
                            spectro = round(spectro,4)
                            lline = "%s\t" % spectro
                            #print(lline)
                            ffile.write(lline)
                        # one row written 
                        ffile.write("\n")
                    ffile.close
                plt.close()
            

        
#################################################################################
####################  main program      #########################################
#################################################################################
def main():
    if(fileORfolder == "file"):
        trim_wav()
        time_sample()
        create_sonogram_list()
        with multiprocessing.Pool(processes=num_cores) as pool: # Use os.cpu_count() for max processes
            pool.map(create_sonogram, file_paths)
        print("\nsound extractions are complete\n")    
    if(fileORfolder == "folder"):
        trim_wav_batch()
        time_sample_batch()
        create_sonogram_batch_list()
        with multiprocessing.Pool(processes=num_cores) as pool: # Use os.cpu_count() for max processes
            pool.map(create_sonogram_batch, file_paths)
        print("\nsound extractions are complete\n")
###############################################################
if __name__ == '__main__':
    main()
    
    