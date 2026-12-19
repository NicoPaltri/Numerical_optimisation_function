function main_problem16()
% Assignment 1.1, Problem 16. Resume saved runs or compute missing results.
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'matlab_file'),fullfile(root,'experiments'));
out = fullfile(root,'results');
problem16_fd_study();
problem16_random(out);
problem16_tables(out);
problem16_topview(out);
end
