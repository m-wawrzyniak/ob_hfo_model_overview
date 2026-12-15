
### CHANNEL MAP

"""
mapa1_2d = [[48, 55, 49, 54, 50, 53, 51, 52,],
         [56, 63, 57, 62, 58, 61, 59, 60,],
         [33, 40, 32, 41, 35, 39, 37, 36,],
         [43, 34, 45, 38, 44, 42, 47, 46,],
         [29, 20, 25, 18, 21, 19, 17, 16,],
         [23, 30, 22, 31, 24, 28, 27, 26,],
         [0, 7, 1, 6, 2, 5, 3, 4,],
         [8, 15, 9, 14, 10, 13, 11, 12],]

coordinates_map1_grid_pos = np.zeros((64, 2))
for x in range(8):
    for y in range(8):
        channel_id_map2d = mapa1_2d[x][-y-1 ]
        coordinates_map1_grid_pos[channel_id_map2d] = [x, -y + 7]

coordinates_map1 = coordinates_map1_grid_pos * np.array([200.0, 200.0])
for i in range(64):
    print(i, coordinates_map1[i])
"""

### SPECTROGRAM METHOD
'''
def plot_spectrogram(raw, channel_name, output_path):
    sfreq = raw.info['sfreq']
    data = raw.get_data(picks=[channel_name])[0]
    f1, t1, Sxx1 = spectrogram(data, fs=sfreq, nperseg=int(sfreq))
    plt.figure(figsize=(10, 6))
    plt.pcolormesh(t1, f1, 10 * np.log10(Sxx1), shading='gouraud', cmap='Greys')
    plt.colorbar(label='Power')
    plt.xlabel('Time')
    plt.ylabel('Frequency')
    plt.title(f'Spectrogram of {channel_name}')
    plt.ylim([0, 300])
    plt.savefig(f"{output_path}")
    plt.show()


spectrum1 = raw.compute_psd(method="welch", picks=channel_name, n_fft=2 ** 15)
    pxx_raw, f_raw = spectrum1.get_data(return_freqs=True)
    pxx_raw_mean = pxx_raw.mean(axis=0)
'''

