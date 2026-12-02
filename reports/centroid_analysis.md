# Local centroid coverage

The source CSVs contain 93 distinct observed coordinate pairs across 11 community-area IDs.
The assignment helper selects the nearest observed point using great-circle distance and rejects matches farther than 2 km.
This is an approximation based on the trip files, not a community-area boundary lookup. Addresses outside the represented area IDs or farther than the threshold are rejected.

community_area  observed_centroid_pairs  coordinate_observations  dominant_latitude  dominant_longitude  dominant_pair_observations
            22                        3                   274275          41.919225          -87.671446                      113952
            24                       17                  3019428          41.901207          -87.676356                      817065
            28                       15                  8567880          41.885281          -87.657233                     2400807
            31                       10                   748550          41.850266          -87.667569                      281497
            32                        6                  9579991          41.880994          -87.632746                     3657651
            33                        4                  2526500          41.859350          -87.617358                     1685339
            34                        4                   441950          41.851018          -87.635092                      322619
            35                        3                    84026          41.841691          -87.612564                       38674
            60                        5                    46162          41.844661          -87.649072                       13590
             7                        5                   786895          41.914616          -87.631717                      446313
             8                       21                 15541419          41.892042          -87.631864                     1840938